import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.optimize import root


class AnkleConfig:
    ankle_center = np.array([0.00278380, 0.00132720, -0.07285200])

    # --- 前连杆 ---
    L_f = 0.24820153
    R_crank_f = 0.02844293
    M_f = np.array([0.00285580, 0.02121000, 0.16340000])
    axis_f = np.array([0.00000000, 1.00000000, 0.00000000])
    u_f = np.array([-0.02800000, 0.00500000, 0.00000000])
    D_init = np.array([-0.02496626, 0.01632708, -0.08485200])
    branch_f = -1

    # --- 后连杆 ---
    L_b = 0.19325889
    R_crank_b = 0.02844293
    M_b = np.array([0.00285580, 0.02121000, 0.10837000])
    axis_b = np.array([0.00000000, 1.00000000, 0.00000000])
    u_b = np.array([0.02800000, 0.00500000, 0.00000000])
    C_init = np.array([0.03053374, 0.01632732, -0.08485200])
    branch_b = 1


# =================================================================
# 正运动学解算器核心 (Numerical FK Solver)
# =================================================================
class ForwardAnkleFK:
    def __init__(self, cfg=AnkleConfig):
        self.cfg = cfg
        
        # 预先计算脚掌连接点相对于物理旋转中心的相对坐标
        self.D_rel = self.cfg.D_init - self.cfg.ankle_center
        self.C_rel = self.cfg.C_init - self.cfg.ankle_center
        
        # 预存常数平方值以加快计算速度
        self.Lf_sq = self.cfg.L_f**2
        self.Lb_sq = self.cfg.L_b**2

    def solve(self, theta_f_rad, theta_b_rad, initial_guess=[0.0, 0.0]):
        """
        正运动学解算函数
        输入: 前电机当前真实角度, 后电机当前真实角度, 上一次的姿态猜测
        输出: 当前脚踝真实的 Pitch 和 Roll (弧度)
        initial_guess: 初始猜测值 / 初值
        """
        # 根据电机的当前角度，算出曲柄末端在 3D 空间里的绝对物理坐标
        # 使用轴角旋转公式计算曲柄绕着电机轴旋转后的相对向量
        rot_motor_f = R.from_rotvec(theta_f_rad * self.cfg.axis_f)
        rot_motor_b = R.from_rotvec(theta_b_rad * self.cfg.axis_b)
        
        # 得到曲柄末端(也就是连杆上端点)的当前绝对坐标
        self.P_f = self.cfg.M_f + rot_motor_f.apply(self.cfg.u_f)
        self.P_b = self.cfg.M_b + rot_motor_b.apply(self.cfg.u_b)

        # 调用 scipy 的数值求解器寻找最优 Pitch 和 Roll
        # method='hybrd' 极其高效，专门求解非线性方程组
        sol = root(self._residual_equations, x0=initial_guess, method='hybr')

        if sol.success:
            pitch, roll = sol.x
            return pitch, roll
        else:
            print("FK 数值迭代失败不收敛！可能电机角度超出了物理极限。")
            return None, None

    def _residual_equations(self, x):
        """
        误差/残差评估函数 (给 scipy 用的)
        x: [猜测的 pitch, 猜测的 roll]
        返回: [前连杆长度误差, 后连杆长度误差]
        """
        pitch_guess, roll_guess = x
        
        # A. 假设脚踝在这个猜测的 Pitch 和 Roll 下，计算脚掌连接点的绝对坐标
        # 注意 euler_order 必须和你 IK 里保持绝对一致！(这里用 'yx')
        rot_ankle = R.from_euler('yx', [pitch_guess, roll_guess], degrees=False)
        D_guess = rot_ankle.apply(self.D_rel) + self.cfg.ankle_center
        C_guess = rot_ankle.apply(self.C_rel) + self.cfg.ankle_center
        
        # B. 算一算这个猜测的姿态下，拉杆被拉成了多长？
        # C. 误差 = (猜测算出的拉杆长度的平方) - (拉杆真实物理长度的平方)
        err_f = np.sum((D_guess - self.P_f)**2) - self.Lf_sq
        err_b = np.sum((C_guess - self.P_b)**2) - self.Lb_sq
        
        # 当这两个误差都逼近 0 时，说明我们猜到了真实的物理姿态
        return [err_f, err_b]


# =================================================================
# 终极闭环测试 (Round-Trip Verification)
# =================================================================
if __name__ == "__main__":
    # 为了测试闭环，引入IK 求解器(如果不想在同一个文件里，把这段测试代码拿出去调用就行)
    class StandaloneAnkleIK:
        def __init__(self, cfg=AnkleConfig):
            self.cfg = cfg
            self.w_f = np.cross(self.cfg.axis_f, self.cfg.u_f)
            self.w_b = np.cross(self.cfg.axis_b, self.cfg.u_b)
        def solve(self, t_p, t_r):
            rot = R.from_euler('yx', [t_p, t_r], degrees=False)
            D_new = rot.apply(self.cfg.D_init - self.cfg.ankle_center) + self.cfg.ankle_center
            C_new = rot.apply(self.cfg.C_init - self.cfg.ankle_center) + self.cfg.ankle_center
            def solve_crank(T, M, u, w, R_c, L, b):
                d = M - T
                A = 2 * np.dot(d, w); B = 2 * np.dot(d, u); C = L**2 - np.dot(d, d) - R_c**2
                return np.arctan2(A, B) + b * np.arctan2(np.sqrt(A**2+B**2-C**2), C)
            return solve_crank(D_new, self.cfg.M_f, self.cfg.u_f, self.w_f, self.cfg.R_crank_f, self.cfg.L_f, self.cfg.branch_f), \
                   solve_crank(C_new, self.cfg.M_b, self.cfg.u_b, self.w_b, self.cfg.R_crank_b, self.cfg.L_b, self.cfg.branch_b)

    # 实例化正向和逆向求解器
    ik_solver = StandaloneAnkleIK(AnkleConfig)
    fk_solver = ForwardAnkleFK(AnkleConfig)

    print("========================================")
    print("      并联脚踝 IK <-> FK 闭环验证       ")
    print("========================================")

    # 设定一个真机期望达到的真实目标姿态
    true_pitch = np.deg2rad(18.5)
    true_roll  = np.deg2rad(-6.2)
    print(f"[阶段1: 目标指令] Pitch: {np.rad2deg(true_pitch):.2f}°, Roll: {np.rad2deg(true_roll):.2f}°")

    # IK: 算出发给电机的指令
    motor_f, motor_b = ik_solver.solve(true_pitch, true_roll)
    print(f"[阶段2: IK求解] -> 发送给电机: M_f = {motor_f:.4f} rad, M_b = {motor_b:.4f} rad")

    # FK: 假装我们从真机编码器读回了刚才的电机角度，反算出脚踝现在在哪
    # 注意: initial_guess 很重要！
    calc_pitch, calc_roll = fk_solver.solve(motor_f, motor_b, initial_guess=[0.0, 0.0])
    
    print(f"[阶段3: FK反算] <- 从编码器读回: Pitch = {np.rad2deg(calc_pitch):.2f}°, Roll = {np.rad2deg(calc_roll):.2f}°")

    # 4. 验证精度
    err_p = abs(true_pitch - calc_pitch)
    err_r = abs(true_roll - calc_roll)
    print(f"\n✅ 闭环计算误差: Pitch差值 = {err_p:.2e} rad, Roll差值 = {err_r:.2e} rad")
    if err_p < 1e-6 and err_r < 1e-6:
        print("🎉 完美收敛！你的正逆运动学体系完全对应！")