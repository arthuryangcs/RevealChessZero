# def set_session_config(per_process_gpu_memory_fraction=None, allow_growth=None, device_list='0'):
#     """
#
#     :param allow_growth: When necessary, reserve memory
#     :param float per_process_gpu_memory_fraction: specify GPU memory usage as 0 to 1
#
#     :return:
#     """
#     import tensorflow as tf
#     import keras.backend as K
#
#     config = tf.ConfigProto(
#         gpu_options=tf.GPUOptions(
#             per_process_gpu_memory_fraction=per_process_gpu_memory_fraction,
#             allow_growth=allow_growth,
#             visible_device_list=device_list
#         )
#     )
#     sess = tf.Session(config=config)
#     K.set_session(sess)

def set_session_config(per_process_gpu_memory_fraction=None, allow_growth=None, device_list='0'):
    """
    配置 TensorFlow 2.x 的 GPU 运行参数（兼容 CPU 环境）
    :param allow_growth: bool，是否动态增长 GPU 内存（需要时再分配）
    :param per_process_gpu_memory_fraction: float，GPU 内存使用比例（0-1），与 allow_growth 互斥
    :param device_list: str，指定可见 GPU 设备编号（如 '0' 表示第 1 块 GPU，'0,1' 表示第 1、2 块）
    :return: None
    """
    import tensorflow as tf

    # 1. 指定可见 GPU 设备
    tf.config.set_visible_devices([], 'GPU')  # 先默认隐藏所有 GPU
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        # 筛选用户指定的 GPU 设备
        visible_gpus = [gpus[int(idx)] for idx in device_list.split(',') if idx.isdigit()]
        tf.config.set_visible_devices(visible_gpus, 'GPU')

        # 2. 配置 GPU 内存使用规则（二选一，优先 allow_growth）
        for gpu in visible_gpus:
            if allow_growth:
                # 动态增长内存（推荐，避免占用全部 GPU 内存）
                tf.config.experimental.set_memory_growth(gpu, True)
            elif per_process_gpu_memory_fraction is not None and 0 < per_process_gpu_memory_fraction <= 1:
                # 限制 GPU 内存使用比例
                total_memory = tf.config.experimental.get_memory_info(gpu)['total']
                limit_memory = int(total_memory * per_process_gpu_memory_fraction)
                tf.config.set_logical_device_configuration(
                    gpu,
                    [tf.config.LogicalDeviceConfiguration(memory_limit=limit_memory)]
                )

    # 3. TF2.x 无需手动创建 Session，Eager Execution 模式自动管理运行时
    print("GPU/CPU 配置完成：")
    print(f"可见 GPU 设备：{[gpu.name for gpu in tf.config.list_logical_devices('GPU')]}")
    print(f"动态内存增长：{allow_growth if allow_growth is not None else '未设置'}")
    if per_process_gpu_memory_fraction:
        print(f"GPU 内存使用比例：{per_process_gpu_memory_fraction}")
