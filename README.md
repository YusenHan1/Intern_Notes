1.训练加速
DDP
FSDP
Zero-1

CUDA-Graph

2.VLA-RL后训练
Dagger
RL Token
Recap

3.视觉感知
SAM3 像素级图像分割
Rex-Omni 从文字中检测目标，粗定位
VGGT-S 跨视角对齐，匹配
Dino V3 特征匹配

4.VLA 模型
pi05
XR1
GO3
ACT

5.VLA后训练Trick
LoRA
Crop
state drop
AWR

5.Agent
uni-robot-agent
RPent

6.后训练框架
Rlinf
openpi

7.RTC
inference RTC：分成RTC 时序与推理设置与chunk间衔接设置

8.IK
ref_Pose的坐标系

9.训练参数设置
（8张GPU）
micro batch size（8）: 每张GPU每次前向与反向传播处理几个训练样本
梯度累计次数（2）：第一次处理8*8个样本后，先不执行AdamW更新，只保留算出的梯度。随后处理另外64个样本，把新梯度累加上去64+64 = 128
global batch size（128）：每次AdamW 更新，汇总多少个样本的梯度
cosine decay:

10.优化器
Adam
AdamW

11.通信协议
http
ssh
