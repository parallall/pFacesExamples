#include "histogram.h"

#include <array>
#include <cmath>
#include <cstdint>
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

size_t parsePositiveSize(
  const std::shared_ptr<pfacesConfigurationReader>& spCfg,
  const char* key,
  size_t defaultVal) {
  std::string raw = spCfg->readConfigValueString(key);
  if (raw.empty()) {
    return defaultVal;
  }
  const long long parsed = std::stoll(raw);
  if (parsed <= 0) {
    throw std::runtime_error(std::string("Configuration key '") + key + "' must be positive.");
  }
  return static_cast<size_t>(parsed);
}

uint32_t generateSampleByte(size_t idx) {
  uint32_t x = static_cast<uint32_t>(idx) * 747796405U + 2891336453U;
  x = ((x >> ((x >> 28U) + 4U)) ^ x) * 277803737U;
  x = (x >> 22U) ^ x;
  return x & 0xFFU;
}

size_t mergePerDeviceHistograms(void* pPackedKernel, void* pPackedParallelProgram) {
  auto* kernel = static_cast<HistogramKernel*>(static_cast<pfaces2DKernel*>(pPackedKernel));
  auto* program = static_cast<pfacesParallelProgram*>(pPackedParallelProgram);
  const auto& state = kernel->getState();
  if (state->activeDeviceCount <= 1U) {
    return 0U;
  }
  auto* bins = reinterpret_cast<uint32_t*>(program->m_dataPool[state->binsBufIdx].first);
  for (size_t d = 1U; d < state->activeDeviceCount; d++) {
    const uint32_t* devBins = bins + d * state->perDevBinsStrideU32;
    for (size_t b = 0U; b < HistogramState::kNumBins; b++) {
      bins[b] += devBins[b];
    }
  }
  return 0U;
}

size_t verifyHistogramOutput(
  const pfaces2DKernel& /*kernel*/,
  const pfacesParallelProgram& program,
  std::vector<std::shared_ptr<void>>& params) {
  if (params.empty()) {
    throw std::runtime_error("[FAIL] 6_Histogram: missing verification state.");
  }

  const auto state = std::static_pointer_cast<HistogramState>(params[0]);
  const auto* inData = reinterpret_cast<const uint32_t*>(program.m_dataPool[state->inDataBufIdx].first);
  const auto* devBins = reinterpret_cast<const uint32_t*>(program.m_dataPool[state->binsBufIdx].first);
  if (inData == nullptr || devBins == nullptr) {
    throw std::runtime_error("[FAIL] 6_Histogram: data pool buffers are missing.");
  }

  std::array<uint32_t, HistogramState::kNumBins> cpuBins{};
  for (size_t i = 0; i < state->numElements; i++) {
    cpuBins[inData[i] & 0xFFU]++;
  }

  size_t mismatchedBins = 0U;
  size_t firstBadBin = 0U;
  uint64_t totalDevCount = 0U;
  for (size_t b = 0; b < HistogramState::kNumBins; b++) {
    totalDevCount += devBins[b];
    if (devBins[b] != cpuBins[b]) {
      if (mismatchedBins == 0U) {
        firstBadBin = b;
      }
      mismatchedBins++;
    }
  }

  std::ostringstream oss;
  if (mismatchedBins != 0U || totalDevCount != state->numElements) {
    oss << "[FAIL] 6_Histogram: N=" << state->numElements
        << ", mismatched_bins=" << mismatchedBins
        << ", total_dev_count=" << totalDevCount
        << ", first_bad_bin=" << firstBadBin
        << " (device=" << devBins[firstBadBin]
        << ", cpu=" << cpuBins[firstBadBin] << ")";
    std::cerr << oss.str() << std::endl;
    throw std::runtime_error(oss.str());
  }

  oss << "[PASS] 6_Histogram: N=" << state->numElements
      << ", bins=" << HistogramState::kNumBins
      << ", total_count=" << totalDevCount
      << ", bin0=" << devBins[0]
      << ", mismatched_bins=0";
  std::cout << oss.str() << std::endl;
  return 0U;
}

}  // namespace

HistogramKernel::HistogramKernel(
  const std::shared_ptr<pfacesKernelLaunchState>& spLaunchState,
  const std::shared_ptr<pfacesConfigurationReader>& spCfg)
  : pfaces2DKernel(spLaunchState->getDefaultSourceFilePath("histogram"), 1U, 1U, spCfg),
    m_state(std::make_shared<HistogramState>()) {

  if (spCfg) {
    m_state->numElements = parsePositiveSize(spCfg, "num_elements", m_state->numElements);
    m_state->wgSize = parsePositiveSize(spCfg, "wg_size", m_state->wgSize);
    m_state->numGroups = parsePositiveSize(spCfg, "num_groups", m_state->numGroups);
  }

  if (!isPowerOfTwo(m_state->wgSize) || m_state->wgSize > HistogramState::kNumBins) {
    throw std::runtime_error("wg_size must be a power of 2 in [1, 256].");
  }

  const size_t totalThreads = m_state->numGroups * m_state->wgSize;
  setDimensions(totalThreads, 1U);

  const std::string memFile = spLaunchState->getKernelPackPath() + "histogram.mem";

  auto argsZero = pfacesKernelFunctionArguments::loadFromFile(memFile, "zeroBins", {"bins"});
  argsZero.m_baseTypeMultiple[0] = HistogramState::kNumBins;
  addKernelFunction(pfacesKernelFunction("zeroBins", argsZero));

  auto argsHist = pfacesKernelFunctionArguments::loadFromFile(
    memFile, "histogramCompute", {"in_data", "bins", "local_bins"});
  argsHist.m_baseTypeMultiple[0] = m_state->numElements;
  argsHist.m_baseTypeMultiple[2] = HistogramState::kNumBins;
  addKernelFunction(pfacesKernelFunction("histogramCompute", argsHist));

  updateParameters({"@@HIST_N@@"}, {std::to_string(m_state->numElements)});

  std::vector<std::shared_ptr<void>> verifyParams{m_state};
  registerPostExecuteFunction(
    verifyHistogramOutput,
    std::string("Verify 256-bin histogram exact counts against CPU reference"),
    verifyParams);
}

void HistogramKernel::configureParallelProgram(pfacesParallelProgram& parallelProgram) {
  const auto& thisMachine = parallelProgram.getMachine();
  const auto& targetDevices = parallelProgram.getTargetDevicesIndicies();
  const auto& firstDevice = parallelProgram.getTargetDevices()[0];

  for (const auto& devRef : parallelProgram.getTargetDevices()) {
    const size_t maxWg = devRef.get().getInfo<CL_DEVICE_MAX_WORK_GROUP_SIZE>();
    if (m_state->wgSize > maxWg) {
      throw std::runtime_error(
        "wg_size (" + std::to_string(m_state->wgSize) +
        ") exceeds device max work-group size (" + std::to_string(maxWg) + ").");
    }
  }

  const cl::NDRange ndGlobalZero(HistogramState::kNumBins, 1U, 1U);
  const cl::NDRange ndGlobalHist(m_state->numGroups * m_state->wgSize, 1U, 1U);
  const cl::NDRange ndLocal(m_state->wgSize, 1U, 1U);
  const cl::NDRange ndOffset(0U, 0U, 0U);

  const auto memReport = allocateMemory(parallelProgram.m_dataPool, thisMachine, targetDevices, 1U, true);
  m_state->inDataBufIdx = getBufferIndex("histogramCompute", "in_data", memReport);
  m_state->binsBufIdx = getBufferIndex("zeroBins", "bins", memReport);

  const size_t totalBinsBytes = parallelProgram.m_dataPool[m_state->binsBufIdx].second;
  const size_t perDevBinsBytes = totalBinsBytes / targetDevices.size();
  m_state->perDevBinsStrideU32 = perDevBinsBytes / sizeof(uint32_t);

  std::vector<uint32_t> initInput(m_state->numElements);
  for (size_t i = 0; i < m_state->numElements; i++) {
    initInput[i] = generateSampleByte(i);
  }
  memoryWriteArgument(
    parallelProgram.m_dataPool, 1U, 0U,
    reinterpret_cast<const char*>(initInput.data()), initInput.size() * sizeof(uint32_t), 0U);

  // Distribute numGroups across target devices weighted by pfacesParallelAdvisor (function 1: histogramCompute).
  const size_t alignBytes = std::max<size_t>(1U, thisMachine.getGlobalBaseAddressAlignmentBytes(targetDevices));
  pfacesParallelAdvisor advisor(thisMachine, targetDevices);
  cl::NDRange scaledRange(m_state->numGroups * alignBytes, 1U, 1U);
  cl::NDRange scaledOffset(0U, 0U, 0U);
  auto weightJobs = advisor.distributeJob(
    *this,
    1U,
    scaledRange,
    scaledOffset,
    parallelProgram.m_isFixedJobDistribution,
    parallelProgram.m_fixedJobDistribution,
    true,
    false,
    false);

  const size_t activeCount = std::min(weightJobs.size(), m_state->numGroups);
  m_state->activeDeviceCount = activeCount;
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
    auto writeInputJob = std::make_shared<pfacesDeviceWriteJob>(firstDevice, 1U, 3U, 0U);
    parallelProgram.addNetInstruction()->setAsWriteDeviceBuffer(writeInputJob);
    if (parallelProgram.countTargetDevices() > 1U) {
      parallelProgram.addNetInstruction()->setAsBlockingSyncPoint();
    }
  }

  size_t groupCursor = 0U;
  for (size_t i = 0; i < activeCount; i++) {
    const cl::Device& dev = weightJobs[i]->getDevice();
    auto zeroJob = std::make_shared<pfacesDeviceExecuteJob>(dev);
    zeroJob->setKernelFunctionIdx(0U, 1U);
    zeroJob->addTask(std::make_shared<pfacesDeviceExecuteTask>(ndOffset, ndGlobalZero, ndLocal));
    if (parallelProgram.countTargetDevices() > 1U) {
      zeroJob->setSubBufferBase(0U, i * perDevBinsBytes);
      zeroJob->setSubBufferSize(0U, perDevBinsBytes);
    }
    parallelProgram.addNetInstruction()->setAsDeviceExecute(zeroJob);

    auto histJob = std::make_shared<pfacesDeviceExecuteJob>(dev);
    histJob->setKernelFunctionIdx(1U, 3U);
    histJob->addTask(std::make_shared<pfacesDeviceExecuteTask>(
      cl::NDRange(groupCursor * m_state->wgSize, 0U, 0U),
      cl::NDRange(groupsPerJob[i] * m_state->wgSize, 1U, 1U),
      ndLocal));
    if (parallelProgram.countTargetDevices() > 1U) {
      histJob->setSubBufferBase(1U, i * perDevBinsBytes);
      histJob->setSubBufferSize(1U, perDevBinsBytes);
    }
    parallelProgram.addNetInstruction()->setAsDeviceExecute(histJob);
    groupCursor += groupsPerJob[i];
  }
  parallelProgram.addNetInstruction()->setAsBlockingSyncPoint();

  auto readBinsJob = std::make_shared<pfacesDeviceReadJob>(firstDevice, 0U, 1U, 0U);
  parallelProgram.addNetInstruction()->setAsReadDeviceBuffer(readBinsJob);
  parallelProgram.addNetInstruction()->setAsBlockingSyncPoint();

  if (activeCount > 1U) {
    parallelProgram.addNetInstruction()->setAsHostFunction(mergePerDeviceHistograms, "mergePerDeviceHistograms");
  }

  parallelProgram.m_Universal_globalNDRange = ndGlobalHist;
  parallelProgram.m_Universal_offsetNDRange = ndOffset;
  parallelProgram.m_Process_globalNDRange = ndGlobalHist;
  parallelProgram.m_Process_offsetNDRange = ndOffset;
}

void HistogramKernel::configureTuneParallelProgram(
  pfacesParallelProgram& tuneParallelProgram, size_t targetFunctionIdx) {
  const auto& thisMachine = tuneParallelProgram.getMachine();
  const auto& targetDevices = tuneParallelProgram.getTargetDevicesIndicies();
  const auto& thisDevice = tuneParallelProgram.getTargetDevices()[0];

  const cl::NDRange ndGlobalZero(HistogramState::kNumBins, 1U, 1U);
  const cl::NDRange ndGlobalHist(m_state->numGroups * m_state->wgSize, 1U, 1U);
  const cl::NDRange ndLocal(m_state->wgSize, 1U, 1U);
  const cl::NDRange ndOffset(0U, 0U, 0U);

  allocateMemory(tuneParallelProgram.m_dataPool, thisMachine, targetDevices, 1U, true);

  auto tuneJob = std::make_shared<pfacesDeviceExecuteJob>(thisDevice);
  if (targetFunctionIdx == 0U) {
    tuneJob->setKernelFunctionIdx(0U, 1U);
    tuneJob->addTask(std::make_shared<pfacesDeviceExecuteTask>(ndOffset, ndGlobalZero, ndLocal));
    tuneParallelProgram.m_Universal_globalNDRange = ndGlobalZero;
    tuneParallelProgram.m_Process_globalNDRange = ndGlobalZero;
  } else {
    tuneJob->setKernelFunctionIdx(1U, 3U);
    tuneJob->addTask(std::make_shared<pfacesDeviceExecuteTask>(ndOffset, ndGlobalHist, ndLocal));
    tuneParallelProgram.m_Universal_globalNDRange = ndGlobalHist;
    tuneParallelProgram.m_Process_globalNDRange = ndGlobalHist;
  }

  tuneParallelProgram.m_spInstructionList.clear();
  tuneParallelProgram.addNetInstruction()->setAsDeviceExecute(tuneJob);
  tuneParallelProgram.addNetInstruction()->setAsBlockingSyncPoint();

  tuneParallelProgram.m_Universal_offsetNDRange = ndOffset;
  tuneParallelProgram.m_Process_offsetNDRange = ndOffset;
  tuneParallelProgram.m_isInitialized = true;
}

}  // namespace pFacesExamples

PFACES_REGISTER_LOADABLE_KERNEL(pFacesExamples::HistogramKernel)
