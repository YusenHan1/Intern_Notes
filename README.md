1.训练加速
DDP
  优化器，梯度，模型参数都不分片
FSDP
  优化器，梯度，模型参数都分片
DeepSpeed:
  Zero-1 优化器分片；梯度不分片；模型参数不分片
  Zero-2 优化器分片；梯度分片；模型参数不分片
  Zero-3 优化器分片；梯度分片；模型参数分片

CUDA-Graph

2.VLA-RL后训练
Dagger
RL Token：
Recap：Pi06的RL后训练方式
  1.训练一个基础VLA模型
  2.跑VLA模型，计算return。最后一帧为成功的话value为0，然后前面每一个时间步的动作value为-1。return也就变成了距离终点还有多少步的progress。若最后一帧为失败则value为很大的负值return也同样按照每步-1去计算。“return是直接计算到trajectory结束的”
  3.有了value的Ground Truth之后训练一个预测return的critic网络。可以预测某时间帧的return值。
  4.计算 advantage：设置估计窗口为N步，将这N步的实际reward之和，加上critic在t+N时刻预测的value，再减去critic在t时刻预测的value。跟预先设置的threshold进行比较。若比该threshold要大，则标注为1，若小则标注为0。“执行这段动作后的累计奖励＋未来价值”减去“执行前的价值”
  5.把标注作为input输入给VLA重新进行训练。
  6.inference的时候输入input为1让模型输出好的流形。
  
3.视觉感知
SAM3 像素级图像分割
Rex-Omni 从文字中检测目标，粗定位
VGGT-S 跨视角对齐，匹配
Dino V3 特征匹配

4.VLA 模型
Flow Matching:
  从纯噪音开始，预测目标为(Ground Truth X -  Noise)
  
pi05:
  pi05跟pi0存在的区别主要有两点，一个是state信息的传入，pi0是传给action expert，pi05则是经过tokenization后传给VLM。
  第二个不同则是去噪时间步的嵌入不同，pi0的去噪时间步嵌入的方式是直接跟actionchunk进行concat，而pi05的去噪时间步经过正弦余弦编码，然后经过一个MLP之后传入到action expert的每个transformer block，在block开始处通过一个线性层得到s(t) scale; b(t) shift; g(t) gate三种系数，归一化后的特征被改成：h = (1+s(t)) * h' + b(t)
XR1
GO3
ACT
ResNet

5.VLA后训练Trick
LoRA
Crop
state drop
AWR

5.VLA结果分析
loss
算子活跃度
热力图

5.Agent
uni-robot-agent
RPent：采用 ReAct 式交互的 RUA harness

6.后训练框架
Rlinf
openpi

7.RTC
inference RTC：分成RTC 时序与推理设置与chunk间衔接设置
training RTC：推理的时候传入固定的前缀长度，让模型在训练的时候就学会如何跟前缀衔接。
  有多种小tricks：
    1. 训练的时候前缀有50%的概率没有，不让模型对前缀强依赖。
    2. 训练的时候前缀的长度2~6帧随机，不让模型对前缀长度强依赖。
    3. 
  

8.IK
ref_Pose的坐标系

9.训练参数设置
（8张GPU）
micro batch size（8）: 每张GPU每次前向与反向传播处理几个训练样本
梯度累计次数（2）：第一次处理8*8个样本后，先不执行AdamW更新，只保留算出的梯度。随后处理另外64个样本，把新梯度累加上去64+64 = 128
global batch size（128）：每次AdamW 更新，汇总多少个样本的梯度
cosine decay:
学习率调度器：openpi_cosine决定训练过程中学习率如何变化
  开头 100 steps 的 Warmup。
  后续按余弦曲线逐渐降低学习率。
  配置的最低学习率为 2.5e-5。

10.优化器
Adam
AdamW
Fused AdamW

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

GRPO：Group Relative Policy Optimization
  训练过程与PPO非常相似，但绕过critic模型估计return的这个部分，改用使用同起点跑8个rollout，平均这些rollout来得到return。此外还要加入一个KL散度的约束，不让策略变化过大。其余所有与PPO算法一致。
  GRPO 用同题多次采样的相对奖励，替代 PPO 中依赖 critic 的优势估计，以减少模型开销和价值学习的困难。

PPO和GRPO的问题是PPO/GRPO 通过调整动作的概率来提高期望回报；它们的具体更新公式需要计算动作概率，以及新旧策略的概率比值（重要性采样权重）。

GRRL：字节VLA模型，在线学习一个噪声预测器。
  遥操作收集的数据中有重试环节，将重试的起始帧人工标出，然后取该帧的前面一段作为失败样本。
  通过成功与失败样本训练一个critic网络来预测每一帧的Q（表示执行相应动作后的预期折扣累计奖励）。
  有了critic网络之后用critic网络给训练集打分，动作窗口内的 Q 均值有没有下降超过阈值 δ，删除对应的次优样本。
  用剩下的训练集来训练VLA。
  得到VLA之后开始rollout，用rollout的300条数据给critic网络进行更新。
  critic网络得到更新之后进入在线环节
    1.先热身，离线版跑几百局，更新critic认识模型自己的动作
    2.跑一小批，每局看成没成，记录进经验池。两个池子，旧的，最近的各抽取一半。
    3.练打分的，critic接着学，再学一个Q给噪声打分，噪声变出的动作得到几分它就几分。
    4.练挑噪声的，噪声预测器往分高的方向挪。离线训练时，加入对噪声大小的约束。VLA 的初始噪声来自标准正态分布，数值特别大的噪声很罕见。在线时，噪声预测器为了提高 critic 的评分，可能输出越来越极端的噪声，使 VLA 进入训练时不熟悉的输入区域。因此要加这个约束。练几十步回到2再跑一批
    
  

13.数据精度：
 FP32
 BF16

14.Linux 小操作：
  fzf 历史命令搜索 ctrl + R
  lsof -i :18870
  vim:
    i 
    esc
    :wq + enter
    :q! + enter
  top
  -i
  tcp udp
  nvidia-smi

15. WorldModel
    Fast-WAM:  Fast-WAM希望通过直接使用Video DiT的结果的方式提高推理速度。因此训练阶段让video DiT去预测未来画面，让action DiT去根据video DiT的产出预测未来动作。其实本质上就是给我们的VLA的VLM头（这里是Video DiT)加了一层预测未来图像的训练目标，然后再利用这个VLM的KV cache去完成剩下的动作推理。

    JEPA: 一种联合学习表征和表征预测的框架：编码器把观测转成隐空间表征，预测器根据上下文预测目标表征，而不要求重建原始像素。用于世界建模时，可以加入动作条件，预测行动后的未来表征，再结合策略或规划器选择动作。解码器、多模态和分层结构都是可选扩展。LeCun 更广泛的设想是通过不同抽象层级、不同时间尺度的预测，支持长程规划与控制。
