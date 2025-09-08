Knowledge Distillation in Deep Learning

Knowledge distillation (KD) is a model compression and transfer technique where a large, accurate “teacher” network (or ensemble) transfers its knowledge to a smaller “student” network. The student is trained not only on the ground-truth labels but also to mimic the teacher’s output distribution (its soft targets) for each input
ar5iv.labs.arxiv.org
docs.pytorch.org
. This is motivated by deployment needs: large neural nets (or ensembles) often cannot be used on resource-constrained devices (mobile/embedded) due to high latency or memory. In practice, distilling an ensemble into one model or a bulky model into a compact one yields a smaller model that approaches the teacher’s accuracy but is much cheaper to run
ar5iv.labs.arxiv.org
docs.pytorch.org
. Moreover, the teacher’s soft outputs carry rich information: even very low probabilities for “wrong” classes encode useful structure (e.g. an image of a BMW might have a tiny probability of being a “garbage truck” that is still much larger than for a “carrot”
ar5iv.labs.arxiv.org
). These soft targets have higher entropy and lower gradient variance than one-hot labels, so a student can often learn faster or with less data from them
ar5iv.labs.arxiv.org
. In short, knowledge distillation lets a student generalize like its teacher by training on the teacher’s softened output distribution (often with a higher softmax temperature) plus the usual label loss
ar5iv.labs.arxiv.org
ar5iv.labs.arxiv.org
.

Mathematical Formulation

Let a teacher network produce logits $z^{(T)}_i$ (unnormalized scores) and a student produce logits $z^{(S)}_i$ for classes $i=1,\dots,C$. We use a temperature parameter $T>0$ to soften the output distribution. The softened softmax probability of class $i$ is

𝑝
𝑖
(
𝑇
)
=
exp
⁡
(
𝑧
𝑖
/
𝑇
)
∑
𝑗
exp
⁡
(
𝑧
𝑗
/
𝑇
)
.
p
i
(T)
	​

=
∑
j
	​

exp(z
j
	​

/T)
exp(z
i
	​

/T)
	​

.

When $T=1$ this is the normal softmax, and when $T>1$ the output distribution is “softer” (more uniform)
ar5iv.labs.arxiv.org
. During training, both teacher and student softmax use the same high temperature $T$ to compute “soft targets” for distillation, while at test time the student reverts to $T=1$.

The distillation loss is usually the Kullback–Leibler (KL) divergence (or cross-entropy) between the teacher’s soft distribution and the student’s soft distribution at temperature $T$. In practice one often writes:

𝐿
K
D
  
=
  
𝑇
2
⋅
K
L
(
𝑝
teacher
(
𝑇
)
  
∥
  
𝑝
student
(
𝑇
)
)
,
L
KD
	​

=T
2
⋅KL(p
teacher
(T)
	​

∥p
student
(T)
	​

),

where the factor $T^2$ accounts for gradient scaling
ar5iv.labs.arxiv.org
. Equivalently, since $\mathrm{KL}(p|q)=H(p,q)-H(p)$ differs from cross-entropy by a constant, minimizing the KL term is effectively achieved by using the cross-entropy loss with the teacher’s soft targets.

In addition to the distillation loss, the student is trained on the true labels via the standard cross-entropy $L_{\rm CE}(y, z^{(S)})$ at $T=1$. The two losses are combined in a weighted sum. A common formulation is:

𝐿
t
o
t
a
l
  
=
  
𝛼
 
𝐿
C
E
(
𝑦
,
  
𝑧
(
𝑆
)
)
  
+
  
(
1
−
𝛼
)
 
𝐿
K
D
,
L
total
	​

=αL
CE
	​

(y,z
(S)
)+(1−α)L
KD
	​

,

where $0\le \alpha \le 1$ balances the hard-label loss and the distillation loss
ar5iv.labs.arxiv.org
. Hinton et al. recommend a smaller weight on the hard-label term (e.g. $\alpha=0.5$) because the soft-target loss often carries richer gradients
ar5iv.labs.arxiv.org
. In code, one often computes:

Teacher probabilities: $q_i = \mathrm{softmax}(z^{(T)}_i/T)$,

Student log-probabilities: $\ell_i = \log\mathrm{softmax}(z^{(S)}_i/T)$,

Then $L_{\rm KD} = T^2 \sum_i q_i,(\log q_i - \ell_i)$.

The combined objective encourages the student to match both the teacher’s belief over classes and the ground-truth label.

Pipeline and Architecture

A typical knowledge-distillation pipeline involves two neural networks:

Teacher network: A large, high-capacity model (or an ensemble) trained on the task. It produces logits $z^{(T)}$ and thus a probability distribution over classes. The teacher remains fixed during distillation. Its job is to provide informative soft targets.

Student network: A smaller, compact model we want to train. It produces logits $z^{(S)}$ and is trained to both predict the correct labels and mimic the teacher’s softened outputs.

During training, each input batch is fed through both networks (the teacher in evaluation mode, no gradient). The teacher’s logits are divided by $T$ and passed through softmax to get a softened distribution. The student’s logits are likewise divided by $T$ and softmaxed (or equivalently use log-softmax for KL). We then compute the KL or cross-entropy loss between these soft distributions (the distillation loss). Simultaneously, we compute the standard cross-entropy loss of the student’s outputs (at $T=1$) against the true labels. The final loss is the weighted sum of these two components
ar5iv.labs.arxiv.org
ar5iv.labs.arxiv.org
.

Key elements in the pipeline:

Logits: The vectors $z^{(T)}, z^{(S)}$ (pre-softmax scores) are crucial. We often work with them both before and after the softmax. Note that matching logits directly (as done in some earlier work) is a limiting case of high-temperature distillation
ar5iv.labs.arxiv.org
ar5iv.labs.arxiv.org
.

Temperature ($T$): Controls softness of distributions. A higher $T$ makes the teacher’s output distribution more uniform, highlighting the small but important differences among classes. The same $T$ is used for the student’s softmax during training, and then reset to $1$ for deployment
ar5iv.labs.arxiv.org
.

Blending weight ($\alpha$): Governs the trade-off between learning from true labels vs. learning from the teacher. For example, setting $\alpha=0.5$ means equal weight, but Hinton et al. found that giving lower weight to the hard-label term often works best
ar5iv.labs.arxiv.org
.

A simple schematic is: Teacher → Softmax@T → Soft targets; Student → Softmax@T; compute KL; also Student → Softmax@1 → Cross-Entropy with labels; combine losses. The student’s parameters are updated (teacher’s parameters are fixed). After training, the student’s softmax returns to $T=1$ for inference.

Hyperparameters and Effects

Temperature ($T$): Higher values produce softer target distributions. Typical values range from 2 to 20. Hinton et al. report that small student networks often do best with intermediate $T$ (e.g. 2.5–4)
ar5iv.labs.arxiv.org
. If $T$ is too low (≈1), the teacher’s outputs are nearly one-hot and contain little extra information. If $T$ is too high, all outputs become almost uniform. The factor $T^2$ in the loss compensates for gradient scale changes
ar5iv.labs.arxiv.org
.

Blending weight ($\alpha$): This controls the fraction of the loss from the ground-truth labels versus the distillation term. For instance, $\alpha=0.5$ means equal emphasis. In practice one might tune $\alpha\in[0.1,0.9]$. A larger $\alpha$ biases learning toward the true labels, a smaller $\alpha$ emphasizes mimicking the teacher. Hinton et al. often used $\alpha=0.5$ (i.e. 0.5 on the cross-entropy with true labels)
ar5iv.labs.arxiv.org
.

Optimizers: Any SGD-type optimizer works. Common choices are SGD with momentum or Adam. There’s no special requirement; one simply optimizes the student’s parameters. Note that, because soft targets have lower gradient variance, one can often safely use a larger learning rate or fewer epochs than in standard training
ar5iv.labs.arxiv.org
.

Learning rate and schedule: As above, distillation can stabilize training, often allowing faster convergence. Still, typical best practices (LR decay, warmup) apply.

Batch size, epochs, etc.: Standard choices for the dataset (e.g. CIFAR-10) are used. There is no extra requirement beyond normal training.

Mathematical Summary

Softmax with temperature: $p_i = \exp(z_i/T)/\sum_j \exp(z_j/T)$
ar5iv.labs.arxiv.org
.

Distillation (soft-target) loss: $L_{\rm KD} = T^2 \sum_i q_i \log(q_i / s_i)$, where $q_i$ = teacher’s softened probability and $s_i$ = student’s softened probability. Equivalently use KLDivLoss.

Hard-label loss: $L_{\rm CE} = -\sum_i y_i \log(\mathrm{softmax}(z^{(S)}_i))$ at $T=1$.

Total loss: $L = \alpha,L_{\rm CE} + (1-\alpha),L_{\rm KD}$ (or vice versa, depending on convention). The $T^2$ factor ensures relative gradients are stable
ar5iv.labs.arxiv.org
.

PyTorch Implementation Example

Below is a simplified PyTorch example of knowledge distillation for CIFAR-10. We define a teacher and student model, and train the student with the distillation loss. Comments explain each key part:

import torch
import torch.nn as nn
import torch.nn.functional as F

# Example: define teacher and student CNNs (simplified). 
# In practice, load a pre-trained teacher.
class TeacherNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3,64,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64,128,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(8*8*128, 256), nn.ReLU(),
            nn.Linear(256, 10)
        )
    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)

class StudentNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3,32,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(8*8*64, 128), nn.ReLU(),
            nn.Linear(128, 10)
        )
    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
teacher = TeacherNet().to(device)
student = StudentNet().to(device)

# Assume the teacher is pre-trained; set eval mode and disable gradients.
teacher.eval()
for param in teacher.parameters():
    param.requires_grad = False

# Hyperparameters for distillation
T = 4.0   # temperature parameter
alpha = 0.5  # weight for true-label loss vs. distillation loss
optimizer = torch.optim.Adam(student.parameters(), lr=1e-3)
criterion_ce = nn.CrossEntropyLoss()
criterion_kd = nn.KLDivLoss(reduction='batchmean')

# Training loop (one epoch example)
for (inputs, labels) in train_loader:
    inputs, labels = inputs.to(device), labels.to(device)
    optimizer.zero_grad()
    # Forward pass teacher (no grad)
    with torch.no_grad():
        logits_T = teacher(inputs)
    # Forward pass student
    logits_S = student(inputs)
    # Compute distillation loss (soft targets)
    # Note: KLDivLoss expects log-probs for student and probs for teacher
    p_teacher = F.softmax(logits_T / T, dim=1)
    log_p_student = F.log_softmax(logits_S / T, dim=1)
    loss_kd = criterion_kd(log_p_student, p_teacher) * (T * T)
    # Compute standard cross-entropy with true labels
    loss_ce = criterion_ce(logits_S, labels)
    # Combined loss
    loss = alpha * loss_ce + (1.0 - alpha) * loss_kd
    loss.backward()
    optimizer.step()


Explanation of the code parameters:

T (temperature) raises the logits, softening the probability distribution from the teacher. Here $T=4$ means a fairly soft distribution.

alpha is the weight for the hard-label loss (loss_ce). We set alpha=0.5 so we balance the two losses equally (but one may tune this).

criterion_kd is KL divergence. We multiply by T*T to scale the gradients as per Hinton’s recommendation
ar5iv.labs.arxiv.org
.

We set teacher.eval() and disable its gradients since the teacher is fixed.

Optimizer can be any (we use Adam). Learning rate, batch size, etc., are as usual for CIFAR-10.

During training, for each batch we compute the teacher’s soft targets p_teacher and the student’s log-probabilities log_p_student at temperature $T$. We then form the distillation loss loss_kd and the normal cross-entropy loss_ce, and optimize their weighted sum. After training, one would evaluate the student on test data at temperature 1.

Explanation of Key Parameters

Temperature (T): Higher $T$ smooths the logits. In the code, increasing T would make p_teacher more uniform, giving more weight to smaller logit differences. Typical $T$ is tuned on a validation set.

Alpha (α): Blending factor for losses. With alpha=0.5, the student learns equally from hard labels and soft targets. Setting alpha=1 ignores distillation, alpha=0 ignores true labels. Often $\alpha\approx0.5$–$0.9$ yields best results
ar5iv.labs.arxiv.org
ar5iv.labs.arxiv.org
.

Optimizer: We chose Adam; one could also use SGD with momentum. The choice does not affect the distillation concept.

Learning rate: We used 1e-3 here. Note that distillation often tolerates a larger LR because the soft targets stabilize training
ar5iv.labs.arxiv.org
.

Loss functions: CrossEntropyLoss for hard labels, KLDivLoss for distillation. When using KLDiv, remember to apply log_softmax on the student and softmax on the teacher outputs.

Variations and Extensions

Knowledge distillation has many variants beyond the basic logits-only approach:

Feature/Intermediate Layer Matching: Instead of only using final outputs, the student can be trained to match the teacher’s intermediate representations (feature maps or “hints”)
ar5iv.labs.arxiv.org
. For example, FitNets (Romero et al., 2015) guide the student with a regression loss on a hidden layer of the teacher
ar5iv.labs.arxiv.org
.

Attention Transfer: Some methods (e.g. Zagoruyko & Komodakis 2017) define “attention maps” from teacher feature maps and train the student to mimic these maps
ar5iv.labs.arxiv.org
. This encourages the student to focus on similar regions of the input as the teacher.

Relation-based Distillation: One can also transfer the teacher’s knowledge of relationships (e.g. distances or correlations between sample representations) to the student, beyond pointwise outputs or features.

Multi-Teacher Distillation: When multiple teacher models are available, their outputs can be combined. The simplest approach is to average the teachers’ soft outputs as the target
ar5iv.labs.arxiv.org
. More advanced schemes train the student to mimic several teachers either jointly or sequentially.

Self/Online Distillation: In some setups the student learns from itself (deep supervision) or from peer students without a fixed pretrained teacher. There are also “born-again networks” where a sequence of students teach subsequent generations.

Each of these extensions builds on the core idea of KD – leveraging learned knowledge beyond the hard labels – to improve student performance in various scenarios
ar5iv.labs.arxiv.org
ar5iv.labs.arxiv.org
.

References: Foundational principles of distillation (softmax temperature, loss combination) are described by Hinton et al.
ar5iv.labs.arxiv.org
ar5iv.labs.arxiv.org
. Surveys of KD discuss applications and variants in depth
ar5iv.labs.arxiv.org
ar5iv.labs.arxiv.org
. The PyTorch tutorial also provides a practical KD implementation
docs.pytorch.org
. These sources (and others) guided the above explanation.
