# 从 setuptools 库中导入 setup 函数，setuptools 是用于打包 Python 项目的常用工具，setup 函数用于配置包的元数据
from setuptools import setup

# 调用 setup 函数来定义和配置 Python 包
setup(
    # 定义包的名称，其他用户可以使用这个名称来安装和引用该包
    name='gym-pathplan',
    # 定义包的版本号，遵循语义化版本规则，方便用户和开发者了解包的更新情况
    version='0.0.1',
    # 列出该包运行所依赖的其他 Python 包，在安装此包时，pip 会自动安装这些依赖项
    install_requires=['gym', 'numpy', 'matplotlib']
)
