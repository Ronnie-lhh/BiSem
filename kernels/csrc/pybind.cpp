#include <torch/extension.h>
#include <vector>

std::vector<torch::Tensor> activation_quant_int8_cuda(torch::Tensor input);
std::vector<torch::Tensor> gelu_quant_int8_cuda(torch::Tensor input);
std::vector<torch::Tensor> layernorm_quant_int8_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    double eps);

torch::Tensor int8mm_epilogue_cuda(
    torch::Tensor input,
    torch::Tensor x_scale,
    torch::Tensor w_scale,
    torch::Tensor bias);

torch::Tensor bilinear_w1p58_forward_cuda(
    torch::Tensor input,
    torch::Tensor qweight,
    torch::Tensor x_scale,
    torch::Tensor w_scale,
    torch::Tensor bias);

torch::Tensor bilinear_w1p58_forward_float_cuda(
    torch::Tensor input,
    torch::Tensor qweight,
    torch::Tensor w_scale,
    torch::Tensor bias);

torch::Tensor bilinear_w1_forward_cuda(
    torch::Tensor input,
    torch::Tensor qweight,
    torch::Tensor x_scale,
    torch::Tensor w_scale,
    torch::Tensor bias);

torch::Tensor bilinear_w1_forward_float_cuda(
    torch::Tensor input,
    torch::Tensor qweight,
    torch::Tensor w_scale,
    torch::Tensor bias);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("activation_quant_int8", &activation_quant_int8_cuda, "Activation int8 quantization");
  m.def("gelu_quant_int8", &gelu_quant_int8_cuda, "GELU and activation int8 quantization");
  m.def("layernorm_quant_int8", &layernorm_quant_int8_cuda, "LayerNorm and activation int8 quantization");
  m.def("int8mm_epilogue", &int8mm_epilogue_cuda, "Int8 matmul float epilogue");
  m.def("bilinear_w1p58_forward", &bilinear_w1p58_forward_cuda, "BiLinear W1.58A8 forward");
  m.def("bilinear_w1p58_forward_float", &bilinear_w1p58_forward_float_cuda, "BiLinear W1.58A8 float-input forward");
  m.def("bilinear_w1_forward", &bilinear_w1_forward_cuda, "BiLinear W1A8 forward");
  m.def("bilinear_w1_forward_float", &bilinear_w1_forward_float_cuda, "BiLinear W1A8 float-input forward");
}
