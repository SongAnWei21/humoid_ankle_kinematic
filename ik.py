"""
=============================================================================
【并联脚踝机构：真机测量与标定】

本手册详细定义了 IK 求解器中所需的所有几何参数。
在向真机迁移或进行三维测量时，请严格遵循以下定义：

一、 绝对基准系 (Global Frame)
* ankle_center : 脚踝“十字万向节”物理旋转中心在空间中的绝对坐标。
                 [极其重要] 以下所有坐标 (M, D, C) 都必须以此坐标系为基准！

二、 尺寸参数 (Lengths)
* L_f, L_b      : 前/后拉杆的有效物理长度。
                  (测量: 拉杆两端“球铰中心”到“球铰中心”的直线距离，非外壳长度)
* R_crank_f/b   : 前/后电机曲柄的有效半径。
                  (测量: 电机输出轴中心 到 曲柄末端球铰中心 的直线距离)

三、 电机安装参数 (Motor Setup)
* M_f, M_b      : 前/后电机输出轴中心的绝对空间坐标。
* axis_f, axis_b: 电机的正向旋转轴向向量。
                  (举例: 若绕 Y 轴正向旋转则为 [0, 1, 0]；若真机转向相反，改为 [0, -1, 0])

四、 零位标定参数 [Sim2Real 核心] (Zero-Calibration)
* D_init, C_init: 机器人脚掌处于绝对水平(Pitch=0, Roll=0)时，脚掌上前/后球铰中心的坐标。
* u_f, u_b      : 当控制器给电机发送 "0度" 指令时，曲柄的指向向量。
                  (测量: 在 0 刻度时，量出曲柄末端球心坐标，减去 M_f 得到该向量)

五、 构型分支 (Branch Choice)
* branch_f/b    : 解决数学多解问题的标志位 (-1 或 1)。代表连杆是向外折还是向内折。
                  (测试: 若算出的角度导致干涉或穿模，将其符号反转即可)
=============================================================================
"""

import numpy as np
from scipy.spatial.transform import Rotation as R

class AnkleConfig:
    # 基准中心
    ankle_center = np.array([0.00278380, 0.00132720, -0.07285200])

    # 前连杆参数
    L_f = 0.24820153
    R_crank_f = 0.02844293
    M_f = np.array([0.00285580, 0.02121000, 0.16340000])
    axis_f = np.array([0.00000000, 1.00000000, 0.00000000])
    u_f = np.array([-0.02800000, 0.00500000, 0.00000000])
    D_init = np.array([-0.02496626, 0.01632708, -0.08485200])
    branch_f = -1

    # 后连杆参数
    L_b = 0.19325889
    R_crank_b = 0.02844293
    M_b = np.array([0.00285580, 0.02121000, 0.10837000])
    axis_b = np.array([0.00000000, 1.00000000, 0.00000000])
    u_b = np.array([0.02800000, 0.00500000, 0.00000000])
    C_init = np.array([0.03053374, 0.01632732, -0.08485200])
    branch_b = 1


class StandaloneAnkleIK:
    def __init__(self, cfg=AnkleConfig):
        self.cfg = cfg
        self.w_f = np.cross(self.cfg.axis_f, self.cfg.u_f)
        self.w_b = np.cross(self.cfg.axis_b, self.cfg.u_b)

    def solve(self, target_pitch_rad, target_roll_rad):
        # ========================================================
        # [Sim2Real 映射补丁] 
        # 在这里调整数学模型与 MuJoCo/真机的旋转轴对应关系
        # ========================================================
        
        # 调整正负号 (根据你的 XML，axis="0 -1 0" 通常需要取反)
        # 如果 Pitch 动起来方向反了，把 1.0 改成 -1.0
        pitch_sign = -1.0  
        # 如果 Roll 动起来方向反了，把 1.0 改成 -1.0
        roll_sign = -1.0   
        
        math_pitch = target_pitch_rad * pitch_sign
        math_roll = target_roll_rad * roll_sign
        
        # 调整旋转顺位和轴向映射
        # 'yx' 代表：先绕 Y轴(Pitch)转，再绕本地 X轴(Roll)转。
        # 如果发现输入 Pitch 结果脚踝侧翻了 (串台了)，尝试改为 'yx'
        euler_order = 'yx' 
        
        # 最终生成数学旋转矩阵
        rot = R.from_euler(euler_order, [math_pitch, math_roll], degrees=False)
        
        # ========================================================
        
        # 转换到以脚踝为中心的局部坐标系进行纯净旋转
        D_rel = self.cfg.D_init - self.cfg.ankle_center
        C_rel = self.cfg.C_init - self.cfg.ankle_center
        
        D_new = rot.apply(D_rel) + self.cfg.ankle_center
        C_new = rot.apply(C_rel) + self.cfg.ankle_center

        try:
            theta_f = self._solve_crank(D_new, self.cfg.M_f, self.cfg.u_f, self.w_f, self.cfg.R_crank_f, self.cfg.L_f, self.cfg.branch_f)
            theta_b = self._solve_crank(C_new, self.cfg.M_b, self.cfg.u_b, self.w_b, self.cfg.R_crank_b, self.cfg.L_b, self.cfg.branch_b)
            return theta_f, theta_b
        except ValueError as e:
            return None, None

    def _solve_crank(self, Target_Point, M, u, w, R_c, L, branch):
        d = M - Target_Point
        
        A = 2 * np.dot(d, w)
        B = 2 * np.dot(d, u)
        C = L**2 - np.dot(d, d) - R_c**2

        disc = A**2 + B**2 - C**2
        if disc < 0:
            raise ValueError("Target Unreachable")

        theta = np.arctan2(A, B) + branch * np.arctan2(np.sqrt(disc), C)
        return (theta + np.pi) % (2 * np.pi) - np.pi


if __name__ == "__main__":
    # 测试例程
    ik = StandaloneAnkleIK(AnkleConfig)
    cmd_f, cmd_b = ik.solve(0.2, -0.1)
    
    if cmd_f is not None:
        print(f"前电机指令角: {cmd_f:.6f} rad")
        print(f"后电机指令角: {cmd_b:.6f} rad")