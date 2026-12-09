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
ResNet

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

12.RL
PPO: proximal policy optimization-近端策略优化，
  训练分为5个阶段：1.actor rollout 2.计算value 3.计算return 4.训练critic 5.根据advantage(critic和return的差值)更新actor
  1.首先我们需要actor在环境中跑rollout
  2.环境根据结果给我们每个动作的value。这里的value代表这个actor步的瞬间回报。
  3.一条trajectory跑完之后可以拿到每一个时间步的状态和动作所对应的return，return = sum（这个时间步开始到trajectory结束的所有时间帧对应的values的加权求和）
  加权影响的是算return的这个时间步可以看多远，加权越靠近1那么就看得越远，苏黎世的机器狗用0.9988
  4.我们的critic网络需要训练以靠近刚刚的return结果
  5.计算advantage（刚刚实际跑出来的return减去旧critic网络算出来的return，表示这一轮的return比模型认为的平均return好多少）
  6.根据advantage进一步梯度更新actor网络，得到更好的actor策略


  
  
