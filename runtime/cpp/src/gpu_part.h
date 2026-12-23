#pragma once
// Optional vision graph on the Mali GPU: MNN 3.2.5 (system /usr/lib/libMNN.so), OpenCL, FP16 arithmetic.
// Float input and output in ONNX (C) order. The OpenCL kernel tuning is cached next to the caller's cache path.

#include <cstring>
#include <iostream>
#include <memory>
#include <string>

#ifndef SMOLVLA_GPU
// Built without libMNN (e.g. NX-3000-D008-M, no GPU): every GPU request fails with a clear message.
class GpuPart {
 public:
  bool open(const std::string&, const std::string&) {
    std::cerr << "GPU: built without libMNN; use --gpu-vision none" << std::endl;
    return false;
  }
  size_t input_size() const { return 0; }
  size_t output_size() const { return 0; }
  bool run(const float*, float*) { return false; }
};
#else
#include <MNN/Interpreter.hpp>
#include <MNN/Tensor.hpp>

class GpuPart {
 public:
  GpuPart() = default;
  GpuPart(const GpuPart&) = delete;
  GpuPart& operator=(const GpuPart&) = delete;
  ~GpuPart() {
    if (session_) net_->releaseSession(session_);
  }

  bool open(const std::string& model, const std::string& cache) {
    net_.reset(MNN::Interpreter::createFromFile(model.c_str()));
    if (!net_) return fail("cannot load " + model);
    if (!cache.empty()) net_->setCacheFile(cache.c_str());
    MNN::ScheduleConfig sc;
    sc.type = MNN_FORWARD_OPENCL;
    sc.backupType = MNN_FORWARD_OPENCL;  // never fall back to the CPU silently
    sc.numThread = MNN_GPU_TUNING_WIDE | MNN_GPU_MEMORY_BUFFER;
    MNN::BackendConfig bc;
    bc.precision = MNN::BackendConfig::Precision_Low;  // FP16
    bc.power = MNN::BackendConfig::Power_High;
    sc.backendConfig = &bc;
    session_ = net_->createSession(sc);
    if (!session_) return fail("cannot create an OpenCL session for " + model);
    int type = -1;
    if (!net_->getSessionInfo(session_, MNN::Interpreter::BACKENDS, &type) || type != MNN_FORWARD_OPENCL)
      return fail("OpenCL backend unavailable for " + model);
    if (!cache.empty()) net_->updateCacheFile(session_);
    in_ = net_->getSessionInput(session_, nullptr);
    out_ = net_->getSessionOutput(session_, nullptr);
    host_in_.reset(new MNN::Tensor(in_, MNN::Tensor::CAFFE));
    host_out_.reset(new MNN::Tensor(out_, MNN::Tensor::CAFFE));
    return true;
  }
  size_t input_size() const { return host_in_ ? host_in_->elementSize() : 0; }
  size_t output_size() const { return host_out_ ? host_out_->elementSize() : 0; }
  bool run(const float* x, float* y) {
    std::memcpy(host_in_->host<float>(), x, host_in_->size());
    in_->copyFromHostTensor(host_in_.get());
    if (net_->runSession(session_) != MNN::NO_ERROR) return fail("GPU inference failed");
    out_->copyToHostTensor(host_out_.get());
    std::memcpy(y, host_out_->host<float>(), host_out_->size());
    return true;
  }

 private:
  static bool fail(const std::string& what) {
    std::cerr << "GPU: " << what << std::endl;
    return false;
  }
  std::shared_ptr<MNN::Interpreter> net_;
  MNN::Session* session_ = nullptr;
  MNN::Tensor *in_ = nullptr, *out_ = nullptr;
  std::unique_ptr<MNN::Tensor> host_in_, host_out_;
};
#endif  // SMOLVLA_GPU
