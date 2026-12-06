#include "reduction.h"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace pFacesExamples {

namespace {

bool isPowerOfTwo(size_t v) {
  return v > 0U && ((v & (v - 1U)) == 0U);
}

size_t verifyReductionOutput(
  const pfaces2DKernel& kernel,
  const pfacesParallelProgram& program,
  std::vector<std::shared_ptr<void>>& params) {
  std::ignore = kernel;
  if (params.empty())
    throw std::runtime_error("[FAIL] reduction: missing verification state.");

  const auto state = std::static_pointer_cast<ReductionState>(params[0]);
  const auto* inData = reinterpret_cast<const float*>(program.m_dataPool[state->inDataBufIdx].first);
  const auto* finalSum = reinterpret_cast<const float*>(program.m_dataPool[state->finalSumBufIdx].first);
  if (inData == nullptr || finalSum == nullptr)
    throw std::runtime_error("[FAIL] reduction: data pool buffers are missing.");

  // Kahan summation on host in double precision as high-accuracy ground truth.
  double cpuSum = 0.0;
  double comp = 0.0;
  for (size_t i = 0; i < state->numElements; i++) {
    const double y = static_cast<double>(inData[i]) - comp;
    const double t = cpuSum + y;
    comp = (t - cpuSum) - y;
    cpuSum = t;
  }

  const double devSum = static_cast<double>(finalSum[0]);
  const double relErr = std::fabs(devSum - cpuSum) / std::fmax(1.0, std::fabs(cpuSum));

  if (!(relErr <= 1e-4) || !std::isfinite(relErr)) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4)
        << "[FAIL] 3_ParallelReduction: N=" << state->numElements
        << ", device_sum=" << devSum
        << ", cpu_sum=" << cpuSum
        << ", rel_err=" << std::scientific << std::setprecision(3) << relErr;
    std::cerr << oss.str() << std::endl;
    throw std::runtime_error(oss.str());
  }

  std::cout << std::fixed << std::setprecision(4)
            << "[PASS] 3_ParallelReduction: N=" << state->numElements
            << ", device_sum=" << devSum
            << ", cpu_sum=" << cpuSum
            << ", rel_err=" << std::scientific << std::setprecision(3) << relErr
            << std::defaultfloat << std::endl;
  return 0U;
}

}  // namespace

ReductionKernel::ReductionKernel(
  const std::shared_ptr<pfacesKernelLaunchState>& spLaunchState,
  const std::shared_ptr<pfacesConfigurationReader>& spCfg)
  : pfaces2DKernel(spLaunchState->getDefaultSourceFilePath("reduction"), 1U, 1U, spCfg),
    m_state(std::make_shared<ReductionState>()) {

  if (spCfg) {
    m_state->numElements = static_cast<size_t>(std::stoul(spCfg->readConfigValueString("num_elements")));
    m_state->wgSize = static_cast<size_t>(std::stoul(spCfg->readConfigValueString("wg_size")));
    m_state->numGroups = static_cast<size_t>(std::stoul(spCfg->readConfigValueString("num_groups")));
  }

  if (m_state->numElements == 0U || !isPowerOfTwo(m_state->wgSize))
    throw std::runtime_error("num_elements must be > 0 and wg_size must be a power of 2.");
  if (m_state->numGroups == 0U || m_state->numGroups > m_state->wgSize)
    throw std::runtime_error("num_groups must be in [1, wg_size] for two-stage reduction.");

  const size_t totalThreads = m_state->numGroups * m_state->wgSize;
  setDimensions(totalThreads, 1U);

  const std::string memFile = spLaunchState->getKernelPackPath() + "reduction.mem";

  auto argsPartial = pfacesKernelFunctionArguments::loadFromFile(
    memFile, "reducePartial", {"in_data", "partial_sums", "scratch"});
  argsPartial.m_baseTypeMultiple[0] = m_state->numElements;
  argsPartial.m_baseTypeMultiple[1] = m_state->numGroups;
  argsPartial.m_baseTypeMultiple[2] = m_state->wgSize;
  addKernelFunction(pfacesKernelFunction("reducePartial", argsPartial));

  auto argsFinal = pfacesKernelFunctionArguments::loadFromFile(
    memFile, "reduceFinal", {"partial_sums", "final_sum", "scratch"});
  argsFinal.m_baseTypeMultiple[1] = 1U;
  argsFinal.m_baseTypeMultiple[2] = m_state->wgSize;
  addKernelFunction(pfacesKernelFunction("reduceFinal", argsFinal));

  updateParameters(
    {"@@RED_N@@", "@@NUM_GROUPS@@"},
    {std::to_string(m_state->numElements), std::to_string(m_state->numGroups)});

  std::vector<std::shared_ptr<void>> verifyParams{m_state};
  registerPostExecuteFunction(verifyReductionOutput, "Verify two-stage reduction sum against Kahan CPU sum", verifyParams);
}

void ReductionKernel::configureParallelProgram(pfacesParallelProgram& parallelProgram) {
  const auto& thisMachine = parallelProgram.getMachine();
  const auto& targetDevices = parallelProgram.getTargetDevicesIndicies();
  const auto& firstDevice = parallelProgram.getTargetDevices()[0];

  for (const auto& devRef : parallelProgram.getTargetDevices()) {
    const size_t maxWg = devRef.get().getInfo<CL_DEVICE_MAX_WORK_GROUP_SIZE>();
    if (m_state->wgSize > maxWg) {
      throw std::runtime_error(
        "wg_size (" + std::to_string(m_state->wgSize) + ") exceeds max work-group size (" +
        std::to_string(maxWg) + ").");
    }
  }

  const cl::NDRange ndGlobalStage1(m_state->numGroups * m_state->wgSize, 1U, 1U);
  const cl::NDRange ndGlobalStage2(m_state->wgSize, 1U, 1U);
  const cl::NDRange ndLocal(m_state->wgSize, 1U, 1U);
  const cl::NDRange ndOffset(0U, 0U, 0U);

  const auto memReport = allocateMemory(parallelProgram.m_dataPool, thisMachine, targetDevices, 1U, true);
  m_state->inDataBufIdx = getBufferIndex("reducePartial", "in_data", memReport);
  m_state->finalSumBufIdx = getBufferIndex("reduceFinal", "final_sum", memReport);
  const size_t partialBufIdx = getBufferIndex("reducePartial", "partial_sums", memReport);
  const size_t partialBufBytes = parallelProgram.m_dataPool[partialBufIdx].second;
  const size_t perDevPartialBytes = partialBufBytes / targetDevices.size();
  const size_t partialTotalFloats = partialBufBytes / sizeof(float);

  parallelProgram.m_compilerDefinesList.emplace_back("PARTIAL_TOTAL_LEN", std::to_string(partialTotalFloats));

  std::vector<float> initData(m_state->numElements);
  for (size_t i = 0; i < m_state->numElements; i++) {
    initData[i] = 0.25f + 0.01f * static_cast<float>(i % 97U);
  }
  memoryWriteArgument(
    parallelProgram.m_dataPool, 0U, 0U,
    reinterpret_cast<const char*>(initData.data()), initData.size() * sizeof(float), 0U);

  // Distribute numGroups across target devices weighted by pfacesParallelAdvisor.
  const size_t alignBytes = std::max<size_t>(1U, thisMachine.getGlobalBaseAddressAlignmentBytes(targetDevices));
  pfacesParallelAdvisor advisor(thisMachine, targetDevices);
  cl::NDRange scaledRange(m_state->numGroups * alignBytes, 1U, 1U);
  cl::NDRange scaledOffset(0U, 0U, 0U);
  auto weightJobs = advisor.distributeJob(
    *this,
    0U,
    scaledRange,
    scaledOffset,
    parallelProgram.m_isFixedJobDistribution,
    parallelProgram.m_fixedJobDistribution,
    true,
    false,
    false);

  const size_t activeCount = std::min(weightJobs.size(), m_state->numGroups);
  std::vector<size_t> groupsPerJob(activeCount, 1U);
  if (activeCount == 1U) {
    groupsPerJob[0] = m_state->numGroups;
  } else {
    size_t totalScaled = 0U;
    for (size_t i = 0; i < activeCount; i++) {
      totalScaled += weightJobs[i]->getTasks()[0]->ndRangeGlobal[0];
    }
    size_t assigned = 0U;
    for (size_t i = 0; i < activeCount; i++) {
      if (i + 1U == activeCount) {
        groupsPerJob[i] = m_state->numGroups - assigned;
      } else {
        const double frac = static_cast<double>(weightJobs[i]->getTasks()[0]->ndRangeGlobal[0]) /
                            static_cast<double>(std::max<size_t>(1U, totalScaled));
        size_t g = std::max<size_t>(1U, static_cast<size_t>(std::llround(frac * static_cast<double>(m_state->numGroups))));
        const size_t maxAllowed = m_state->numGroups - assigned - (activeCount - 1U - i);
        g = std::min(g, maxAllowed);
        groupsPerJob[i] = g;
        assigned += g;
      }
    }
  }

  if (!parallelProgram.m_useHostMemory) {
    auto writeJob = std::make_shared<pfacesDeviceWriteJob>(firstDevice, 0U, 3U, 0U);
    parallelProgram.addNetInstruction()->setAsWriteDeviceBuffer(writeJob);
    auto writePartialZero = std::make_shared<pfacesDeviceWriteJob>(firstDevice, 0U, 3U, 1U);
    parallelProgram.addNetInstruction()->setAsWriteDeviceBuffer(writePartialZero);
    if (parallelProgram.countTargetDevices() > 1U) {
      parallelProgram.addNetInstruction()->setAsBlockingSyncPoint();
    }
  }

  size_t groupCursor = 0U;
  for (size_t i = 0; i < activeCount; i++) {
    auto stage1Job = std::make_shared<pfacesDeviceExecuteJob>(weightJobs[i]->getDevice());
    stage1Job->setKernelFunctionIdx(0, 3U);
    stage1Job->addTask(std::make_shared<pfacesDeviceExecuteTask>(
      cl::NDRange(groupCursor * m_state->wgSize, 0U, 0U),
      cl::NDRange(groupsPerJob[i] * m_state->wgSize, 1U, 1U),
      ndLocal));
    if (parallelProgram.countTargetDevices() > 1U) {
      stage1Job->setSubBufferBase(1U, i * perDevPartialBytes);
      stage1Job->setSubBufferSize(1U, perDevPartialBytes);
    }
    parallelProgram.addNetInstruction()->setAsDeviceExecute(stage1Job);
    groupCursor += groupsPerJob[i];
  }
  parallelProgram.addNetInstruction()->setAsBlockingSyncPoint();

  // In discrete multi-device mode, gather per-device partial_sums sub-buffers to host and upload to stage-2 device
  // so reduceFinal sees all devices' partial sums coherently across all OpenCL drivers.
  if (!parallelProgram.m_useHostMemory && parallelProgram.countTargetDevices() > 1U) {
    auto gatherPartial = std::make_shared<pfacesDeviceReadJob>(firstDevice, 0U, 3U, 1U);
    parallelProgram.addNetInstruction()->setAsReadDeviceBuffer(gatherPartial);
    parallelProgram.addNetInstruction()->setAsBlockingSyncPoint();
    auto pushPartial = std::make_shared<pfacesDeviceWriteJob>(firstDevice, 0U, 3U, 1U);
    parallelProgram.addNetInstruction()->setAsWriteDeviceBuffer(pushPartial);
    parallelProgram.addNetInstruction()->setAsBlockingSyncPoint();
  }

  auto stage2Job = std::make_shared<pfacesDeviceExecuteJob>(firstDevice);
  stage2Job->setKernelFunctionIdx(1, 3U);
  stage2Job->addTask(std::make_shared<pfacesDeviceExecuteTask>(ndOffset, ndGlobalStage2, ndLocal));
  parallelProgram.addNetInstruction()->setAsDeviceExecute(stage2Job);

  auto readFinalJob = std::make_shared<pfacesDeviceReadJob>(firstDevice, 1U, 3U, 1U);
  parallelProgram.addNetInstruction()->setAsReadDeviceBuffer(readFinalJob);
  parallelProgram.addNetInstruction()->setAsBlockingSyncPoint();

  parallelProgram.m_Universal_globalNDRange = ndGlobalStage1;
  parallelProgram.m_Universal_offsetNDRange = ndOffset;
  parallelProgram.m_Process_globalNDRange = ndGlobalStage1;
  parallelProgram.m_Process_offsetNDRange = ndOffset;
}

void ReductionKernel::configureTuneParallelProgram(
  pfacesParallelProgram& tuneParallelProgram, size_t targetFunctionIdx) {
  const auto& thisMachine = tuneParallelProgram.getMachine();
  const auto& targetDevices = tuneParallelProgram.getTargetDevicesIndicies();
  const auto& thisDevice = tuneParallelProgram.getTargetDevices()[0];

  const cl::NDRange ndGlobalStage1(m_state->numGroups * m_state->wgSize, 1U, 1U);
  const cl::NDRange ndGlobalStage2(m_state->wgSize, 1U, 1U);
  const cl::NDRange ndLocal(m_state->wgSize, 1U, 1U);
  const cl::NDRange ndOffset(0U, 0U, 0U);

  allocateMemory(tuneParallelProgram.m_dataPool, thisMachine, targetDevices, 1U, true);

  auto tuneJob = std::make_shared<pfacesDeviceExecuteJob>(thisDevice);
  if (targetFunctionIdx == 0U) {
    tuneJob->setKernelFunctionIdx(0, 3U);
    tuneJob->addTask(std::make_shared<pfacesDeviceExecuteTask>(ndOffset, ndGlobalStage1, ndLocal));
    tuneParallelProgram.m_Universal_globalNDRange = ndGlobalStage1;
    tuneParallelProgram.m_Process_globalNDRange = ndGlobalStage1;
  } else {
    tuneJob->setKernelFunctionIdx(1, 3U);
    tuneJob->addTask(std::make_shared<pfacesDeviceExecuteTask>(ndOffset, ndGlobalStage2, ndLocal));
    tuneParallelProgram.m_Universal_globalNDRange = ndGlobalStage2;
    tuneParallelProgram.m_Process_globalNDRange = ndGlobalStage2;
  }

  tuneParallelProgram.m_spInstructionList.clear();
  tuneParallelProgram.addNetInstruction()->setAsDeviceExecute(tuneJob);
  tuneParallelProgram.addNetInstruction()->setAsBlockingSyncPoint();

  tuneParallelProgram.m_Universal_offsetNDRange = ndOffset;
  tuneParallelProgram.m_Process_offsetNDRange = ndOffset;
  tuneParallelProgram.m_isInitialized = true;
}

}  // namespace pFacesExamples

PFACES_REGISTER_LOADABLE_KERNEL(pFacesExamples::ReductionKernel)
