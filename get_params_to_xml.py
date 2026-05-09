import mujoco
import numpy as np

def extract_exact_parameters(xml_path):
    print(f"正在从 {xml_path} 提取全局 IK 参数...\n")
    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)

    # 1. 强制复位到 0 度，更新正运动学全局坐标
    mujoco.mj_resetData(model, data)
    mujoco.mj_kinematics(model, data)

    def get_id(obj_type, name):
        return mujoco.mj_name2id(model, obj_type, name)

    # 2. [关键修复] 提取脚踝十字轴的绝对旋转中心
    pitch_id = get_id(mujoco.mjtObj.mjOBJ_JOINT, 'pitch_joint')
    ankle_center = data.xanchor[pitch_id].copy()

    # 3. 提取电机全局坐标和轴向
    mf_joint_id = get_id(mujoco.mjtObj.mjOBJ_JOINT, 'mf_joint')
    mb_joint_id = get_id(mujoco.mjtObj.mjOBJ_JOINT, 'mb_joint')
    
    M_f = data.xanchor[mf_joint_id].copy()
    M_b = data.xanchor[mb_joint_id].copy()
    
    axis_f = data.xaxis[mf_joint_id].copy()
    axis_b = data.xaxis[mb_joint_id].copy()

    # 4. 提取 0 度时的曲柄向量和半径
    mf_site_id = get_id(mujoco.mjtObj.mjOBJ_SITE, 'mf_connect')
    mb_site_id = get_id(mujoco.mjtObj.mjOBJ_SITE, 'mb_connect')
    
    u_f = data.site_xpos[mf_site_id].copy() - M_f
    u_b = data.site_xpos[mb_site_id].copy() - M_b
    
    R_crank_f = np.linalg.norm(u_f)
    R_crank_b = np.linalg.norm(u_b)

    # 5. [对齐代码] 提取连杆下端点在 0 度时的全局坐标 (使用 xanchor)
    f_link_jnt_id = get_id(mujoco.mjtObj.mjOBJ_JOINT, 'f_joint_pitch')
    b_link_jnt_id = get_id(mujoco.mjtObj.mjOBJ_JOINT, 'b_joint_pitch')
    
    D_init_global = data.xanchor[f_link_jnt_id].copy()
    C_init_global = data.xanchor[b_link_jnt_id].copy()

    # 6. [对齐代码] 提取拉杆的确切长度
    f_site_id = get_id(mujoco.mjtObj.mjOBJ_SITE, 'f_connect')
    b_site_id = get_id(mujoco.mjtObj.mjOBJ_SITE, 'b_connect')
    L_f = np.linalg.norm(model.site_pos[f_site_id])
    L_b = np.linalg.norm(model.site_pos[b_site_id])

    # === 打印生成的全局参数配置块 ===
    print("# =========================================================")
    print("# 请将以下代码块原封不动复制到 standalone_ankle_ik.py 中")
    print("# =========================================================")
    print("import numpy as np\n")
    print("class AnkleConfig:")
    print(f"    # 脚踝十字轴旋转中心 (极其重要)")
    print(f"    ankle_center = np.array([{ankle_center[0]:.8f}, {ankle_center[1]:.8f}, {ankle_center[2]:.8f}])\n")

    print(f"    # --- 前连杆 ---")
    print(f"    L_f = {L_f:.8f}")
    print(f"    R_crank_f = {R_crank_f:.8f}")
    print(f"    M_f = np.array([{M_f[0]:.8f}, {M_f[1]:.8f}, {M_f[2]:.8f}])")
    print(f"    axis_f = np.array([{axis_f[0]:.8f}, {axis_f[1]:.8f}, {axis_f[2]:.8f}])")
    print(f"    u_f = np.array([{u_f[0]:.8f}, {u_f[1]:.8f}, {u_f[2]:.8f}])")
    print(f"    D_init = np.array([{D_init_global[0]:.8f}, {D_init_global[1]:.8f}, {D_init_global[2]:.8f}])")
    print(f"    branch_f = -1\n")

    print(f"    # --- 后连杆 ---")
    print(f"    L_b = {L_b:.8f}")
    print(f"    R_crank_b = {R_crank_b:.8f}")
    print(f"    M_b = np.array([{M_b[0]:.8f}, {M_b[1]:.8f}, {M_b[2]:.8f}])")
    print(f"    axis_b = np.array([{axis_b[0]:.8f}, {axis_b[1]:.8f}, {axis_b[2]:.8f}])")
    print(f"    u_b = np.array([{u_b[0]:.8f}, {u_b[1]:.8f}, {u_b[2]:.8f}])")
    print(f"    C_init = np.array([{C_init_global[0]:.8f}, {C_init_global[1]:.8f}, {C_init_global[2]:.8f}])")
    print(f"    branch_b = 1")
    print("# =========================================================")

if __name__ == "__main__":
    extract_exact_parameters("/home/saw/droidup/f1_pitch_roll_urdf/mjcf/f1.xml")