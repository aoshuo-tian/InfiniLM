#pragma once

#include "h3_indexed_adaln.h"
#include "h3_indexed_residual.h"
#include "h3_indexed_rmsnorm_adaln.h"
#include <infinicore/context/context.hpp>
#include <infinicore/tensor.hpp>
#include <stdexcept>

namespace h3indexed {

using infinicore::DataType;
using infinicore::Device;
using infinicore::Size;
using infinicore::Tensor;
namespace context = infinicore::context;

constexpr Size tokens = 27570;
constexpr Size width = 5376;

inline bool eligible(const Tensor &input, const Tensor &table, const Tensor &indices) {
    return input->device().getType() == Device::Type::HYGON && !context::isGraphRecording()
        && input->dtype() == DataType::BF16 && input->ndim() == 3 && input->size(0) == 1
        && input->size(1) == tokens && input->size(2) == width && input->is_contiguous()
        && table->dtype() == input->dtype() && table->device() == input->device()
        && table->ndim() == 2 && table->size(0) > 0 && table->size(0) <= 64
        && table->size(1) == 6 * width && table->is_contiguous()
        && indices->device() == input->device() && indices->dtype() == DataType::I64
        && indices->ndim() == 1 && indices->size(0) == tokens && indices->stride(0) == 1;
}

struct RowArgument {
    uint64_t shape[2];
    int64_t strides[2];
    NineToothedTensor value;

    explicit RowArgument(const Tensor &tensor, Size offset = 0)
        : shape{tensor->size(0), width}, strides{tensor->stride(0), 1},
          value{const_cast<std::byte *>(tensor->data()) + offset * tensor->element_size(), shape, strides} {}
};

inline Tensor modulate(const Tensor &input, const Tensor &table, const Tensor &indices,
                       Size offset, const Tensor &weight = {}, float epsilon = 0) {
    auto output = Tensor::empty(input->shape(), input->dtype(), input->device());
    RowArgument dest(output->squeeze(0)), source(input->squeeze(0));
    RowArgument scale(table, offset + width), shift(table, offset);
    uint64_t index_shape[] = {tokens};
    int64_t unit_stride[] = {1};
    NineToothedTensor index{const_cast<std::byte *>(indices->data()), index_shape, unit_stride};
    context::setDevice(input->device());
    NineToothedResult status;
    if (weight) {
        uint64_t weight_shape[] = {width};
        NineToothedTensor gamma{const_cast<std::byte *>(weight->data()), weight_shape, unit_stride};
        NineToothedTensor eps{&epsilon, nullptr, nullptr};
        status = launch_h3_indexed_rmsnorm_adaln(context::getStream(), dest.value, source.value,
                                                index, gamma, scale.value, shift.value, eps);
    } else {
        status = launch_h3_indexed_adaln(context::getStream(), dest.value, source.value,
                                        index, scale.value, shift.value);
    }
    if (status != 0) throw std::runtime_error("H3 indexed modulation launch failed");
    return output;
}

inline Tensor residual(const Tensor &input, const Tensor &branch, const Tensor &table,
                       const Tensor &indices, Size offset) {
    auto output = Tensor::empty(input->shape(), input->dtype(), input->device());
    RowArgument dest(output->squeeze(0)), source(input->squeeze(0)), update(branch->squeeze(0));
    RowArgument gate(table, offset);
    uint64_t index_shape[] = {tokens};
    int64_t unit_stride[] = {1};
    NineToothedTensor index{const_cast<std::byte *>(indices->data()), index_shape, unit_stride};
    context::setDevice(input->device());
    if (launch_h3_indexed_residual(context::getStream(), dest.value, source.value,
                                   update.value, index, gate.value) != 0) {
        throw std::runtime_error("H3 indexed gated residual launch failed");
    }
    return output;
}

} // namespace h3indexed
