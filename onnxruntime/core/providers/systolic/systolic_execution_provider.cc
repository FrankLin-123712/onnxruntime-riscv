// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/providers/systolic/systolic_execution_provider.h"
#include "core/framework/op_kernel.h"
#include "core/framework/kernel_registry.h"
#include "core/mlas/inc/mlas.h"
#include "core/mlas/inc/systolic_feature_flags.h"
#include <algorithm>
#include "systolic_fwd.h"
#ifdef SYSTOLIC_FP16
#include "core/mlas/inc/systolic_fp16.h"
#endif
#include "core/framework/compute_capability.h"

#ifdef ENABLE_TRAINING
#include "orttraining/training_ops/systolic/systolic_training_kernels.h"
#endif

#ifndef DISABLE_CONTRIB_OPS
#include "contrib_ops/systolic/systolic_contrib_kernels.h"
#endif

#include "fusion/fusion_ops.h"

namespace onnxruntime {

namespace systolic {

// Forward declarations of op kernels

#ifdef SYSTOLIC_INT8
class ONNX_OPERATOR_TYPED_KERNEL_CLASS_NAME(kSystolicExecutionProvider, kOnnxDomain, 10, int8_t, QLinearMatMul);
class ONNX_OPERATOR_TYPED_KERNEL_CLASS_NAME(kSystolicExecutionProvider, kOnnxDomain, 10, int8_t, QLinearConv);
class ONNX_OPERATOR_VERSIONED_TYPED_KERNEL_CLASS_NAME(kSystolicExecutionProvider, kOnnxDomain, 1, 11, int8_t, QLinearConvTranspose);
class ONNX_OPERATOR_TYPED_KERNEL_CLASS_NAME(kSystolicExecutionProvider, kOnnxDomain, 10, int8_t, QLinearConv_nhwc);
#endif

#ifdef SYSTOLIC_FP32
class ONNX_OPERATOR_KERNEL_CLASS_NAME(kSystolicExecutionProvider, kOnnxDomain, 1, Conv1x1_nhwc_nchw);
class ONNX_OPERATOR_VERSIONED_TYPED_KERNEL_CLASS_NAME(kSystolicExecutionProvider, kOnnxDomain, 7, 12, float, Add);
class ONNX_OPERATOR_VERSIONED_TYPED_KERNEL_CLASS_NAME(kSystolicExecutionProvider, kOnnxDomain, 13, 13, float, Add);
class ONNX_OPERATOR_TYPED_KERNEL_CLASS_NAME(kSystolicExecutionProvider, kOnnxDomain, 14, float, Add);
class ONNX_OPERATOR_KERNEL_CLASS_NAME(kSystolicExecutionProvider, kOnnxDomain, 1, AddRelu);
class ONNX_OPERATOR_KERNEL_CLASS_NAME(kSystolicExecutionProvider, kOnnxDomain, 1, InstanceNormalization_nhwc);
class ONNX_OPERATOR_VERSIONED_TYPED_KERNEL_CLASS_NAME(kSystolicExecutionProvider, kOnnxDomain, 1, 8, float, MatMul);
class ONNX_OPERATOR_TYPED_KERNEL_CLASS_NAME(kSystolicExecutionProvider, kOnnxDomain, 9, float, MatMul);
// I have no idea why ORT originally declared Conv v1-10 and 11 as two separate things.
class ONNX_OPERATOR_VERSIONED_KERNEL_CLASS_NAME(kSystolicExecutionProvider, kOnnxDomain, 1, 10, Conv);
class ONNX_OPERATOR_KERNEL_CLASS_NAME(kSystolicExecutionProvider, kOnnxDomain, 11, Conv);
class ONNX_OPERATOR_VERSIONED_KERNEL_CLASS_NAME(kSystolicExecutionProvider, kOnnxDomain, 1, 11, Conv_nhwc);
class ONNX_OPERATOR_VERSIONED_KERNEL_CLASS_NAME(kSystolicExecutionProvider, kOnnxDomain, 1, 11, MaxPool_nhwc);
class ONNX_OPERATOR_VERSIONED_TYPED_KERNEL_CLASS_NAME(kSystolicExecutionProvider, kOnnxDomain, 7, 13, float, Gemm);
#endif

#ifdef SYSTOLIC_FP16
class ONNX_OPERATOR_TYPED_KERNEL_CLASS_NAME(kSystolicExecutionProvider, kOnnxDomain, 9, MLFloat16, MatMul);
class ONNX_OPERATOR_VERSIONED_TYPED_KERNEL_CLASS_NAME(kSystolicExecutionProvider, kOnnxDomain, 1, 8, MLFloat16, MatMul);
class ONNX_OPERATOR_VERSIONED_TYPED_KERNEL_CLASS_NAME(kSystolicExecutionProvider, kOnnxDomain, 7, 13, MLFloat16, Gemm);
class ONNX_OPERATOR_TYPED_KERNEL_CLASS_NAME(kSystolicExecutionProvider, kOnnxDomain, 11, MLFloat16, Conv);
class ONNX_OPERATOR_VERSIONED_TYPED_KERNEL_CLASS_NAME(kSystolicExecutionProvider, kOnnxDomain, 1, 10, MLFloat16, Conv);
class ONNX_OPERATOR_VERSIONED_TYPED_KERNEL_CLASS_NAME(kSystolicExecutionProvider, kOnnxDomain, 1, 11, MLFloat16, Conv_nhwc);
#endif

static Status RegisterSystolicKernels(KernelRegistry& kernel_registry) {
    static const BuildKernelCreateInfoFn function_table[] = {
#ifdef SYSTOLIC_FP16
      BuildKernelCreateInfo<ONNX_OPERATOR_TYPED_KERNEL_CLASS_NAME(kSystolicExecutionProvider, kOnnxDomain, 9, MLFloat16, MatMul)>,
      BuildKernelCreateInfo<ONNX_OPERATOR_VERSIONED_TYPED_KERNEL_CLASS_NAME(kSystolicExecutionProvider, kOnnxDomain, 1, 8, MLFloat16, MatMul)>,
      BuildKernelCreateInfo<ONNX_OPERATOR_VERSIONED_TYPED_KERNEL_CLASS_NAME(kSystolicExecutionProvider, kOnnxDomain, 7, 13, MLFloat16, Gemm)>,
      BuildKernelCreateInfo<ONNX_OPERATOR_TYPED_KERNEL_CLASS_NAME(kSystolicExecutionProvider, kOnnxDomain, 11, MLFloat16, Conv)>,
      BuildKernelCreateInfo<ONNX_OPERATOR_VERSIONED_TYPED_KERNEL_CLASS_NAME(kSystolicExecutionProvider, kOnnxDomain, 1, 10, MLFloat16, Conv)>,
      BuildKernelCreateInfo<ONNX_OPERATOR_VERSIONED_TYPED_KERNEL_CLASS_NAME(kSystolicExecutionProvider, kOnnxDomain, 1, 11, MLFloat16, Conv_nhwc)>,
#endif
#ifdef SYSTOLIC_INT8
      BuildKernelCreateInfo<ONNX_OPERATOR_TYPED_KERNEL_CLASS_NAME(kSystolicExecutionProvider, kOnnxDomain, 10, int8_t, QLinearMatMul)>,
      BuildKernelCreateInfo<ONNX_OPERATOR_TYPED_KERNEL_CLASS_NAME(kSystolicExecutionProvider, kOnnxDomain, 10, int8_t, QLinearConv)>,
      BuildKernelCreateInfo<ONNX_OPERATOR_VERSIONED_TYPED_KERNEL_CLASS_NAME(kSystolicExecutionProvider, kOnnxDomain, 1, 11, int8_t, QLinearConvTranspose)>,
      BuildKernelCreateInfo<ONNX_OPERATOR_TYPED_KERNEL_CLASS_NAME(kSystolicExecutionProvider, kOnnxDomain, 10, int8_t, QLinearConv_nhwc)>, 
#endif
#ifdef SYSTOLIC_FP32
      BuildKernelCreateInfo<ONNX_OPERATOR_KERNEL_CLASS_NAME(kSystolicExecutionProvider, kOnnxDomain, 1, Conv1x1_nhwc_nchw)>,
      BuildKernelCreateInfo<ONNX_OPERATOR_VERSIONED_TYPED_KERNEL_CLASS_NAME(kSystolicExecutionProvider, kOnnxDomain, 7, 12, float, Add)>,
      BuildKernelCreateInfo<ONNX_OPERATOR_VERSIONED_TYPED_KERNEL_CLASS_NAME(kSystolicExecutionProvider, kOnnxDomain, 13, 13, float, Add)>,
      BuildKernelCreateInfo<ONNX_OPERATOR_TYPED_KERNEL_CLASS_NAME(kSystolicExecutionProvider, kOnnxDomain, 14, float, Add)>,
      BuildKernelCreateInfo<ONNX_OPERATOR_KERNEL_CLASS_NAME(kSystolicExecutionProvider, kOnnxDomain, 1, AddRelu)>,
      BuildKernelCreateInfo<ONNX_OPERATOR_KERNEL_CLASS_NAME(kSystolicExecutionProvider, kOnnxDomain, 1, InstanceNormalization_nhwc)>,
      BuildKernelCreateInfo<ONNX_OPERATOR_VERSIONED_TYPED_KERNEL_CLASS_NAME(kSystolicExecutionProvider, kOnnxDomain, 1, 8, float, MatMul)>,
      BuildKernelCreateInfo<ONNX_OPERATOR_TYPED_KERNEL_CLASS_NAME(kSystolicExecutionProvider, kOnnxDomain, 9, float, MatMul)>,
      BuildKernelCreateInfo<ONNX_OPERATOR_VERSIONED_KERNEL_CLASS_NAME(kSystolicExecutionProvider, kOnnxDomain, 1, 10, Conv)>,
      BuildKernelCreateInfo<ONNX_OPERATOR_KERNEL_CLASS_NAME(kSystolicExecutionProvider, kOnnxDomain, 11, Conv)>,
      BuildKernelCreateInfo<ONNX_OPERATOR_VERSIONED_KERNEL_CLASS_NAME(kSystolicExecutionProvider, kOnnxDomain, 1, 11, Conv_nhwc)>,
      BuildKernelCreateInfo<ONNX_OPERATOR_VERSIONED_KERNEL_CLASS_NAME(kSystolicExecutionProvider, kOnnxDomain, 1, 11, MaxPool_nhwc)>,
      BuildKernelCreateInfo<ONNX_OPERATOR_VERSIONED_TYPED_KERNEL_CLASS_NAME(kSystolicExecutionProvider, kOnnxDomain, 7, 13, float, Gemm)>,
#endif
     };

  for (auto& function_table_entry : function_table) {
    ORT_RETURN_IF_ERROR(kernel_registry.Register(function_table_entry()));
  }

  #ifndef DISABLE_CONTRIB_OPS
    ORT_RETURN_IF_ERROR(::onnxruntime::systolic::RegisterSystolicContribKernels(kernel_registry));
  #endif
  #ifdef ENABLE_TRAINING
    ORT_RETURN_IF_ERROR(::onnxruntime::systolic::RegisterSystolicTrainingKernels(kernel_registry));
  #endif


  return Status::OK();
}

struct KernelRegistryAndStatus {
  std::shared_ptr<KernelRegistry> kernel_registry = std::make_shared<KernelRegistry>();
  Status st;
};

KernelRegistryAndStatus GetSystolicKernelRegistry() {
  KernelRegistryAndStatus ret;
  ret.st = RegisterSystolicKernels(*ret.kernel_registry);
  return ret;
}

}  // namespace systolic


void SystolicExecutionProvider::InsertFusedRules(FuseRuleFn rule) {
  fuse_rules_.push_back(rule);
}

std::shared_ptr<KernelRegistry> SystolicExecutionProvider::GetKernelRegistry() const {
  static systolic::KernelRegistryAndStatus k = onnxruntime::systolic::GetSystolicKernelRegistry();
  //throw if the registry failed to initialize
  ORT_THROW_IF_ERROR(k.st);
  return k.kernel_registry;
} 

std::unique_ptr<IDataTransfer> SystolicExecutionProvider::GetDataTransfer() const {
  return std::make_unique<CPUDataTransfer>();
}

char SystolicExecutionProvider::GetAcceleratorMode() const {
  return provider_info_.accelerator_mode;
}

Status SystolicExecutionProvider::OnRunStart() {
#ifdef SYSTOLIC_FP16
  systolic_fp16::RequireRoundToNearest();
#endif
  // CPU mode (0) must not issue RoCC instructions; this also keeps QEMU usable.
  if (provider_info_.accelerator_mode > 0) {
    SystolicFlush();
  }
  return Status::OK();
}

#ifdef SYSTOLIC_FP32
namespace {
// True for the two Add nodes of an exported LayerNorm that ORT's LayerNormFusion matches
// (X -> ReduceMean -> Sub -> Pow -> ReduceMean -> Add -> Sqrt -> Div -> Mul -> Add):
// the epsilon Add (ReduceMean parent, Sqrt child) and the beta Add (Mul parent whose Div
// parent has a Sqrt parent). LayerNormFusion requires every node of the pattern on one EP.
bool IsLayerNormPatternAdd(const Node& add) {
  bool reduce_mean_parent = false;
  for (auto in = add.InputNodesBegin(); in != add.InputNodesEnd(); ++in) {
    if (in->OpType() == "ReduceMean") reduce_mean_parent = true;
    if (in->OpType() != "Mul") continue;
    for (auto div = in->InputNodesBegin(); div != in->InputNodesEnd(); ++div) {
      if (div->OpType() != "Div") continue;
      for (auto sq = div->InputNodesBegin(); sq != div->InputNodesEnd(); ++sq) {
        if (sq->OpType() == "Sqrt") return true;
      }
    }
  }
  if (!reduce_mean_parent) return false;
  for (auto out = add.OutputNodesBegin(); out != add.OutputNodesEnd(); ++out) {
    if (out->OpType() == "Sqrt") return true;
  }
  return false;
}
}  // namespace
#endif

std::vector<std::unique_ptr<ComputeCapability>>
SystolicExecutionProvider::GetCapability(const onnxruntime::GraphViewer& graph,
                                    const std::vector<const KernelRegistry*>& kernel_registries) const {
  std::vector<std::unique_ptr<ComputeCapability>>
      result = IExecutionProvider::GetCapability(graph, kernel_registries);

#ifdef SYSTOLIC_FP32
  // Ablation (S20): ORT_SYSTOLIC_FP32_ADD=0 leaves every FP32 Add/AddRelu to
  // the CPU EP, exactly as before the Systolic Add kernel existed. This also
  // restores ORT's LayerNormFusion, which the Systolic Add had blocked by
  // splitting the LayerNorm pattern across two EPs.
  if (!SystolicFeatureEnabled("ORT_SYSTOLIC_FP32_ADD")) {
    result.erase(std::remove_if(result.begin(), result.end(),
        [&](const std::unique_ptr<ComputeCapability>& capability) {
          const auto& nodes = capability->sub_graph->nodes;
          if (nodes.size() != 1) return false;
          const auto* node = graph.GetNode(nodes[0]);
          return node && node->Domain() == kOnnxDomain &&
                 (node->OpType() == "Add" || node->OpType() == "AddRelu");
        }), result.end());
  } else if (std::getenv("ORT_SYSTOLIC_FP32_ADD_KEEP_LN") != nullptr &&
             std::strcmp(std::getenv("ORT_SYSTOLIC_FP32_ADD_KEEP_LN"), "1") == 0) {
    // ORT_SYSTOLIC_FP32_ADD_KEEP_LN=1 (opt-in; unset keeps the previous behaviour):
    // claim bias and residual Adds, but leave the Adds of each LayerNorm pattern on
    // the CPU EP so that LayerNormFusion still fuses the whole pattern.
    result.erase(std::remove_if(result.begin(), result.end(),
        [&](const std::unique_ptr<ComputeCapability>& capability) {
          const auto& nodes = capability->sub_graph->nodes;
          if (nodes.size() != 1) return false;
          const auto* node = graph.GetNode(nodes[0]);
          return node && node->Domain() == kOnnxDomain && node->OpType() == "Add" &&
                 IsLayerNormPatternAdd(*node);
        }), result.end());
  }
#endif

  for (auto& rule : fuse_rules_) {
    rule(graph, result);
  }
  return result;
}

void SystolicExecutionProvider::SetupFusedRules() {
  InsertFusedRules(onnxruntime::systolic::qlinearconv_relu_fuse());
#ifndef DISABLE_CONTRIB_OPS
  InsertFusedRules(onnxruntime::systolic::qlinearadd_relu_fuse());
#endif
}

}  // namespace onnxruntime
