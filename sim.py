import mujoco
import mujoco.viewer
import time
import sys
import numpy as np
import kinematics


xml_path = "/home/saw/droidup/f1_pitch_roll_urdf/mjcf/f1.xml"
try:
    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)
except Exception as e:
    print(f"模型加载失败，请检查 XML 文件和 STL 网格路径: {e}")
    exit()

def read_motor_states(model, data):
    """
    读取电机的真实角度和速度 (模拟真机上的编码器读取)
    """
    mf_joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'mf_joint')
    mb_joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'mb_joint')

    mf_angle = data.qpos[model.jnt_qposadr[mf_joint_id]]
    mb_angle = data.qpos[model.jnt_qposadr[mb_joint_id]]

    mf_vel = data.qvel[model.jnt_dofadr[mf_joint_id]]
    mb_vel = data.qvel[model.jnt_dofadr[mb_joint_id]]

    return mf_angle, mb_angle, mf_vel, mb_vel

def set_motor_angles(model, data, f_target_angle, b_target_angle):
    """控制电机指令下发"""
    f_motor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, 'f_motor')
    b_motor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, 'b_motor')

    data.ctrl[f_motor_id] = f_target_angle
    data.ctrl[b_motor_id] = b_target_angle


if __name__ == "__main__":
    # 设定控制频率 
    control_rate = 50.0  # 50Hz 控制频率
    control_dt = 1.0 / control_rate
    sim_dt = model.opt.timestep 

    # 实例化算法模块 
    # 1. 逆运动学求解器 (用于下发指令)
    ik_solver = kinematics.StandaloneAnkleIK(kinematics.AnkleConfig)
    # 2. 全栈状态观测器 (用于从传感器重构物理状态)
    estimator = kinematics.AnkleStateEstimator(kinematics.AnkleConfig)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        print(f"仿真开始... 物理步长: {sim_dt}s, 控制周期: {control_dt}s ({control_rate}Hz)")
        loop_count = 0

        while viewer.is_running():
            step_start = time.time()
            t = data.time

            # ==========================================
            # [步骤 1] 大脑指令：生成目标脚踝姿态 (20度画圆摆动)
            # ==========================================
            amplitude = np.deg2rad(20)
            target_pitch = amplitude * np.sin(2 * np.pi * 0.5 * t)
            target_roll = amplitude * np.cos(2 * np.pi * 0.5 * t)

            # ==========================================
            # [步骤 2] IK 解算：将目标姿态转化为电机目标角度
            # ==========================================
            try:
                target_f, target_b = ik_solver.solve(target_pitch, target_roll)
            except ValueError as e:
                print(f"运动学解算失败 (机构干涉或超限): {e}")
                target_f, target_b = 0.0, 0.0  # 故障保护

            # ==========================================
            # [步骤 3] 硬件执行：下发指令并步进物理引擎
            # ==========================================
            set_motor_angles(model, data, target_f, target_b)
            
            target_sim_time = data.time + control_dt
            while data.time < target_sim_time:
                mujoco.mj_step(model, data)
            
            # ==========================================
            # [步骤 4] 传感器读取：获取真实电机状态 (模拟编码器)
            # ==========================================
            mf_a, mb_a, mf_v, mb_v = read_motor_states(model, data)

            # ==========================================
            # [步骤 5] 状态估计器：通过传感器重构脚踝的真实空间状态
            # ==========================================
            est_p, est_r, est_dp, est_dr = estimator.update(mf_a, mb_a, mf_v, mb_v)

            # ==========================================
            # 实时无刷屏仪表盘 (10Hz 刷新)
            # ==========================================
            if loop_count % 5 == 0:
                err_p = np.rad2deg(target_pitch - est_p)
                err_r = np.rad2deg(target_roll - est_r)

                # \033[6A 的意思是光标向上移动 6 行
                # \033[K  的意思是清除光标到行尾的内容（防止旧数据残留）
                dashboard_text = (
                    f"\033[6A\033[K[Time: {data.time:06.2f}s] 🟢 实时状态监控仪\n"
                    f"\033[K🎯 目标输入 -> Pitch: {np.rad2deg(target_pitch):+6.2f}°, Roll: {np.rad2deg(target_roll):+6.2f}°\n"
                    f"\033[K⚙️ 电机实测 -> 前角: {mf_a:+6.3f}rad, 后角: {mb_a:+6.3f}rad | 前速: {mf_v:+6.3f}, 后速: {mb_v:+6.3f}\n"
                    f"\033[K✅ 重构姿态 -> Pitch: {np.rad2deg(est_p):+6.2f}°, Roll: {np.rad2deg(est_r):+6.2f}°\n"
                    f"\033[K🚀 重构速度 -> d_Pitch: {est_dp:+6.3f} rad/s, d_Roll: {est_dr:+6.3f} rad/s\n"
                    f"\033[K📉 跟踪误差 -> Pitch误差: {err_p:+6.3f}°, Roll误差: {err_r:+6.3f}°\n"
                )
                
                # 写入终端并强制刷新
                sys.stdout.write(dashboard_text)
                sys.stdout.flush()

            loop_count += 1
            viewer.sync()
            
            # 真实时间同步补偿
            time_elapsed = time.time() - step_start
            time_to_sleep = control_dt - time_elapsed
            if time_to_sleep > 0:
                time.sleep(time_to_sleep)