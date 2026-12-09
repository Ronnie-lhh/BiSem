from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension


setup(
    name="bisem_cuda_kernels",
    ext_modules=[
        CUDAExtension(
            name="bisem_cuda_kernels",
            sources=["csrc/pybind.cpp", "csrc/bilinear_cuda.cu"],
            extra_compile_args={"cxx": ["-O3"], "nvcc": ["-O3"]},
        )
    ],
    cmdclass={"build_ext": BuildExtension.with_options(use_ninja=False)},
)
