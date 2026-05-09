"""
=============================================================================
【并联脚踝机构：全栈状态估计器 (State Estimator) 完整部署版】

包含：
1. 硬件参数配置 (AnkleConfig)
2. 精确 3D 逆运动学 (StandaloneAnkleIK)
3. 数值正运动学 (ForwardAnkleFK)
4. 速度运动学与状态重构 (AnkleStateEstimator)
=============================================================================
"""

import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.optimize import root

# =================================================================
# 1. 真机硬件绝对物理参数配置 (依据提取结果)
# =================================================================
class AnkleConfig:
    # 脚踝“十字万向节”物理旋转中心
    ankle_center = np.array([0.00278380, 0.00132720, -0.07285200])

    # --- 前连杆机构 (Front Linkage) ---
    L_f = 0.24820153          # 前拉杆长度
    R_crank_f = 0.02844293    # 前电机曲柄半径
    M_f = np.array([0.00285580, 0.02121000, 0.16340000]) # 前电机中心绝对坐标
    axis_f = np.array([0.00000000, 1.00000000, 0.00000000]) # 前电机旋转轴 (Y轴)
    u_f = np.array([-0.02800000, 0.00500000, 0.00000000])   # 0度时前曲柄向量
    D_init = np.array([-0.02496626, 0.01632708, -0.08485200]) # 零位时前拉杆下端点坐标
    branch_f = -1             # 前装配分支

    # --- 后连杆机构 (Back Linkage) ---
    L_b = 0.19325889          # 后拉杆长度
    R_crank_b = 0.02844293    # 后电机曲柄半径
    M_b = np.array([0.00285580, 0.02121000, 0.10837000]) # 后电机中心绝对坐标
    axis_b = np.array([0.00000000, 1.00000000, 0.00000000]) # 后电机旋转轴 (Y轴)
    u_b = np.array([0.02800000, 0.00500000, 0.00000000])    # 0度时后曲柄向量
    C_init = np.array([0.03053374, 0.01632732, -0.08485200])  # 零位时后拉杆下端点坐标
    branch_b = 1              # 后装配分支


# =================================================================
# 2. 独立纯数学逆运动学 (IK)
# =================================================================
class StandaloneAnkleIK:
    def __init__(self, cfg=AnkleConfig):
        self.cfg = cfg
        # 预计算 w 向量 (构建电机旋转 2D 平面)
        self.w_f = np.cross(self.cfg.axis_f, self.cfg.u_f)
        self.w_b = np.cross(self.cfg.axis_b, self.cfg.u_b)

    def solve(self, target_pitch_rad, target_roll_rad):
        # 此处可以配置 Sim2Real 映射补丁 (如果正负号相反，在此修改)
        math_pitch = target_pitch_rad * 1.0  
        math_roll = target_roll_rad * 1.0    
        euler_order = 'yx' 
        
        rot = R.from_euler(euler_order, [math_pitch, math_roll], degrees=False)
        
        # 转换到以脚踝为中心的局部坐标系进行纯净旋转，然后再切回全局坐标
        D_rel = self.cfg.D_init - self.cfg.ankle_center
        C_rel = self.cfg.C_init - self.cfg.ankle_center
        
        D_new = rot.apply(D_rel) + self.cfg.ankle_center
        C_new = rot.apply(C_rel) + self.cfg.ankle_center

        try:
            theta_f = self._solve_crank(D_new, self.cfg.M_f, self.cfg.u_f, self.w_f, self.cfg.R_crank_f, self.cfg.L_f, self.cfg.branch_f)
            theta_b = self._solve_crank(C_new, self.cfg.M_b, self.cfg.u_b, self.w_b, self.cfg.R_crank_b, self.cfg.L_b, self.cfg.branch_b)
            return theta_f, theta_b
        except ValueError:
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


# =================================================================
# 3. 数值正运动学 (FK)
# =================================================================
class ForwardAnkleFK:
    def __init__(self, cfg=AnkleConfig):
        self.cfg = cfg
        self.D_rel = self.cfg.D_init - self.cfg.ankle_center
        self.C_rel = self.cfg.C_init - self.cfg.ankle_center
        self.Lf_sq = self.cfg.L_f**2
        self.Lb_sq = self.cfg.L_b**2

    def solve(self, theta_f_rad, theta_b_rad, initial_guess=[0.0, 0.0]):
        # 计算曲柄末端(连杆上端点)的当前绝对物理坐标
        rot_motor_f = R.from_rotvec(theta_f_rad * self.cfg.axis_f)
        rot_motor_b = R.from_rotvec(theta_b_rad * self.cfg.axis_b)
        
        self.P_f = self.cfg.M_f + rot_motor_f.apply(self.cfg.u_f)
        self.P_b = self.cfg.M_b + rot_motor_b.apply(self.cfg.u_b)

        # 调用 hybr 算法求解，tol=1e-10 保证极高精度
        sol = root(self._residual_equations, x0=initial_guess, method='hybr', tol=1e-10)

        if sol.success:
            return sol.x[0], sol.x[1]
        else:
            return None, None

    def _residual_equations(self, x):
        pitch_guess, roll_guess = x
        
        # 使用相同的映射补丁
        math_pitch = pitch_guess * 1.0
        math_roll = roll_guess * 1.0
        
        rot_ankle = R.from_euler('yx', [math_pitch, math_roll], degrees=False)
        D_guess = rot_ankle.apply(self.D_rel) + self.cfg.ankle_center
        C_guess = rot_ankle.apply(self.C_rel) + self.cfg.ankle_center
        
        # 评估当前猜测的拉杆长度误差
        err_f = np.sum((D_guess - self.P_f)**2) - self.Lf_sq
        err_b = np.sum((C_guess - self.P_b)**2) - self.Lb_sq
        return [err_f, err_b]


# =================================================================
# 4. 终极状态观测器 (State Estimator)
# =================================================================
class AnkleStateEstimator:
    def __init__(self, cfg=AnkleConfig):
        self.cfg = cfg
        self.ik = StandaloneAnkleIK(cfg)
        self.fk = ForwardAnkleFK(cfg)
        
        # 记忆上一帧状态以加速 FK 迭代
        self.last_pitch = 0.0
        self.last_roll = 0.0
        
        # 用于计算差分雅可比矩阵的微小扰动步长
        self.epsilon = 1e-5

    def update(self, motor_f_pos, motor_b_pos, motor_f_vel, motor_b_vel):
        """
        在真机/仿真循环中高频调用
        输入: 编码器真实位置 (rad), 编码器真实速度 (rad/s)
        输出: 脚踝真实 Pitch(rad), Roll(rad), Pitch速度(rad/s), Roll速度(rad/s)
        """
        # --- 1. 正运动学获取当前物理姿态 ---
        current_pitch, current_roll = self.fk.solve(
            motor_f_pos, motor_b_pos, 
            initial_guess=[self.last_pitch, self.last_roll]
        )
        
        if current_pitch is None:
            # 不收敛时保持上一帧状态，避免控制系统崩溃
            return self.last_pitch, self.last_roll, 0.0, 0.0
            
        self.last_pitch = current_pitch
        self.last_roll = current_roll

        # --- 2. 差分法实时求解雅可比矩阵 (Jacobian) ---
        tf_p_plus, tb_p_plus = self.ik.solve(current_pitch + self.epsilon, current_roll)
        tf_p_minus, tb_p_minus = self.ik.solve(current_pitch - self.epsilon, current_roll)
        d_tf_dp = (tf_p_plus - tf_p_minus) / (2 * self.epsilon)
        d_tb_dp = (tb_p_plus - tb_p_minus) / (2 * self.epsilon)

        tf_r_plus, tb_r_plus = self.ik.solve(current_pitch, current_roll + self.epsilon)
        tf_r_minus, tb_r_minus = self.ik.solve(current_pitch, current_roll - self.epsilon)
        d_tf_dr = (tf_r_plus - tf_r_minus) / (2 * self.epsilon)
        d_tb_dr = (tb_r_plus - tb_r_minus) / (2 * self.epsilon)

        J_ik = np.array([
            [d_tf_dp, d_tf_dr],
            [d_tb_dp, d_tb_dr]
        ])

        # --- 3. 速度映射 (计算末端角速度) ---
        det = np.linalg.det(J_ik)
        if abs(det) < 1e-6:
            # 奇异点保护，避免矩阵求逆爆炸
            J_fk = np.linalg.pinv(J_ik)
        else:
            J_fk = np.linalg.inv(J_ik)
            
        motor_vels = np.array([motor_f_vel, motor_b_vel])
        ankle_vels = J_fk @ motor_vels
        
        pitch_vel = ankle_vels[0]
        roll_vel = ankle_vels[1]

        return current_pitch, current_roll, pitch_vel, roll_vel


# =================================================================
# 5. 综合闭环测试例程
# =================================================================
if __name__ == "__main__":
    print("==================================================")
    print("      并联脚踝全栈状态估计器 (Sim2Real 测试)      ")
    print("==================================================")
    
    # 1. 初始化观测器
    estimator = AnkleStateEstimator()
    
    # 2. 模拟环境：假设 RL 输出一个目标命令，驱动电机到达特定位置
    target_pitch = np.deg2rad(15.0)
    target_roll = np.deg2rad(-5.0)
    print(f"[阶段1] 期望脚踝姿态 : Pitch={np.rad2deg(target_pitch):.2f}°, Roll={np.rad2deg(target_roll):.2f}°")
    
    # 调用 IK 算出电机的理论目标角度
    ik_solver = StandaloneAnkleIK()
    cmd_f, cmd_b = ik_solver.solve(target_pitch, target_roll)
    
    # 3. 模拟硬件传感器回传：不仅回传了角度，还回传了当前正在运动的速度
    sim_encoder_f_pos = cmd_f
    sim_encoder_b_pos = cmd_b
    sim_encoder_f_vel = 2.5   # 前电机当前转速 2.5 rad/s
    sim_encoder_b_vel = -1.2  # 后电机当前转速 -1.2 rad/s
    
    print(f"[阶段2] 编码器传感器 : 前电机={sim_encoder_f_pos:.4f}rad, 后电机={sim_encoder_b_pos:.4f}rad")
    print(f"                       前转速={sim_encoder_f_vel:.2f}rad/s, 后转速={sim_encoder_b_vel:.2f}rad/s")
    
    # 4. 核心执行：把传感器数据丢给观测器，重构出脚踝的完整物理状态
    # 这个函数就是你在真机主循环里唯一需要调用的接口！
    est_p, est_r, est_dp, est_dr = estimator.update(
        motor_f_pos = sim_encoder_f_pos, 
        motor_b_pos = sim_encoder_b_pos, 
        motor_f_vel = sim_encoder_f_vel, 
        motor_b_vel = sim_encoder_b_vel
    )
    
    print("--------------------------------------------------")
    print("[阶段3] 状态估计器 (State Estimator) 重构结果:")
    print(f"✅ 姿态观测 (Observation) : Pitch = {np.rad2deg(est_p):.4f}°, Roll = {np.rad2deg(est_r):.4f}°")
    print(f"✅ 速度观测 (Observation) : d_Pitch = {est_dp:.4f} rad/s, d_Roll = {est_dr:.4f} rad/s")
    print("==================================================")