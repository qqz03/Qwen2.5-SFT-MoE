# config.py
from dataclasses import dataclass


@dataclass
class Paths:
    model_dir: str = "/home/qianqz/Model/Qwen2.5-0.5B"
    data_root: str = "/home/qianqz/Dataset"
    work_dir:  str = "/home/qianqz/Qwen-MoE"


@dataclass
class MoEConfig:
    # Qwen2.5-0.5B architectural parameters.
    # hidden=896, intermediate=4864, layers=24
    #
    # Key design choices:
    #   num_experts=8, top_k=2 -> each token activates 25% of the FFN
    #   (2 x 608 = 1216 neurons).
    #   num_experts=4, top_k=2 -> each token activates 50% of the FFN
    #   (2 x 1216 = 2432 neurons).
    #
    # For a very small 0.5B model, retaining only 25% of the FFN capacity is
    # insufficient relative to the original FFN width of 4864.
    # Four experts preserve 50% of the dense FFN capacity, providing a
    # reasonable balance between MoE sparsity and representational capacity.
    num_experts:    int   = 4
    top_k:          int   = 2

    # aux_coef is reduced from 0.01 to 0.001:
    # For a 0.5B model, LM loss is approximately 2.0, while
    # aux_loss = num_experts * coef ~= 4 * 0.01 = 0.04.
    # Although this appears small, the LM loss may decrease to around 1.2 late
    # in training, making the auxiliary term nearly 3% of the objective and
    # potentially affecting convergence. A coefficient of 0.001 is more stable
    # while preserving sufficient load-balancing pressure.
    router_aux_coef: float = 0.001

    # router_temp controls the sharpness of the router softmax.
    # After k-means initialization and normalization, the weight norm is close
    # to 1 and the logit scale is well behaved (~30), so temp=1.0 is suitable.
    # If routing becomes excessively concentrated, temp=2.0 can be used to
    # soften the assignment distribution.
    router_temp:    float = 1.0

    # Calibration set: LIMA contains 1000 examples; 300 examples are sufficient
    # for k-means calibration and reduce initialization time.
    calibrate_samples:           int = 300
    calibrate_max_tokens:        int = 512
    kmeans_max_points_per_layer: int = 15000


@dataclass
class TrainConfig:
    # max_length is reduced from 1024 to 512:
    # The 0.5B model has limited memory requirements but constrained activation
    # capacity; 512 tokens cover most LIMA/SlimOrca examples.
    # Training with 512 tokens is approximately twice as fast as 1024 because
    # attention has quadratic complexity.
    max_length:       int   = 512

    # effective batch = train_batch_size × grad_accum = 4 × 8 = 32
    # The previous effective batch size was 4 x 4 = 16, which was small; 32
    # provides more stable optimization and smoother convergence.
    train_batch_size: int   = 4
    grad_accum:       int   = 8

    # The learning rate is increased from 2e-5 to 3e-5. The 0.5B model tolerates
    # larger parameter updates, and a slightly higher rate improves convergence.
    # Warmup mitigates early instability.
    lr:             float   = 3e-5
    weight_decay:   float   = 0.01

    # warmup_ratio is increased from 0.03 to 0.05. MoE routers can be unstable
    # early in training, so a longer warmup reduces initial oscillations.
    warmup_ratio:   float   = 0.05

    # epochs are increased from 2 to 3. The datasets are relatively small
    # (stage1 ~= 5000, stage2 ~= 5500), so three epochs better utilize the data.
    epochs_stage1:  int     = 3
    epochs_stage2:  int     = 3

    bf16:           bool    = True
    seed:           int     = 42

    # Stage 1 data: full LIMA (1000) plus a SlimOrca subset (4000).
    # The previous SlimOrca:LIMA ratio of 5000:1000 was too imbalanced; 4:1 is
    # a more balanced mixture.
    stage1_lima_max:     int   = 1000
    stage1_slimorca_max: int   = 4000

    # Stage 2: MetaMathQA 5000 plus 15% Stage 1 replay to mitigate forgetting
    # (increased slightly from the previous 10%).
    stage2_metamath_max:     int   = 5000
    stage2_mix_stage1_ratio: float = 0.15
