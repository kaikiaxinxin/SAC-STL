# 从 OpenAI Gym 库的环境注册模块中导入 register 函数
# 这个函数用于将自定义的环境注册到 Gym 环境列表中，方便后续使用
from gym.envs.registration import register

# 使用 register 函数注册一个名为 'STLPathPlan-v0' 的环境
# id 参数指定了环境的唯一标识符，在创建环境时会使用这个标识符
# entry_point 参数指定了环境类的入口点，这里表示该环境对应的类是 gym_pathplan.envs 模块中的 STL_Problem 类

# 同样使用 register 函数注册另一个名为 'STLPathPlan-v1' 的环境
# 这个环境可能是 'STLPathPlan-v0' 环境的一个变体，比如经过了预处理
# 其对应的类是 gym_pathplan.envs 模块中的 STL_Problem_Preprocess 类
register(
    id='STLPathPlan-v1',
    entry_point='gym_pathplan.envs:STL_Problem_Preprocess',
)

