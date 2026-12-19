# A Layer-by-Layer Comparison of NVIDIA B200 and AMD Instinct MI355X GPU Architectures

**Prasanna Mattegunta**  
**Draft date:** 19 December 2026  
**Status:** Technical-paper draft; specifications and citations require verification before publication.

## Abstract

This paper compares NVIDIA's B200 and AMD's Instinct MI355X data-center accelerators across the GPU package, execution units, matrix engines, memory hierarchy, synchronization model, scale-up interconnect, host integration, software stack, and partitioning. The central question is how each design exposes or hides locality as compute scales across multiple dies. B200 combines two large compute dies behind a high-bandwidth coherent interface and a shared GPU-level cache. MI355X uses multiple compute dies and I/O dies, providing high aggregate memory capacity and a modular package while making locality between compute dies more visible to software. These choices affect the costs of data reuse, synchronization, and multi-GPU communication; peak arithmetic throughput alone does not determine application performance.

The comparison is a documentary architecture study based on vendor specifications, programming documentation, and published microbenchmarking and workload studies. It does not report new measurements. The analysis identifies conditions under which shared-cache access, memory capacity, matrix-unit throughput, or software maturity may dominate, and describes locality-aware techniques that can be evaluated on AMD systems. Publicly announced next-generation products are discussed separately as roadmap context, not as measured results. Because product configurations and software support evolve, the numerical comparisons in this draft should be checked against the cited primary sources before publication.

**Keywords:** GPU architecture; chiplets; cache coherence; memory locality; AMD Instinct; NVIDIA Blackwell; accelerator systems; GPU programming

## 1. Introduction

The growth of large-scale machine learning has increased demand for accelerators with high compute throughput, memory bandwidth, and capacity. As monolithic dies approach reticle and yield constraints, vendors increasingly combine multiple silicon dies in one package. Multi-die design creates a systems problem: compute resources must access memory and communicate across die boundaries, and the hardware or software must manage the resulting locality.

This paper compares two data-center accelerators from different architectural families: NVIDIA B200, based on the Blackwell architecture, and AMD Instinct MI355X, based on CDNA 4. The comparison focuses on the design consequences of their package and memory organizations. It considers eight layers within or directly attached to the GPU and five layers around the accelerator, including scale-up links, networking, host interfaces, software, and partitioning.

The study is guided by three research questions:

1. **RQ1:** How do the package and cache organizations of B200 and MI355X shape data locality and cross-die communication?
2. **RQ2:** How do execution, matrix engines, numerical formats, and synchronization mechanisms affect kernel design?
3. **RQ3:** Under what workload conditions might either architecture's design advantages be most relevant?

The paper's main argument is that architecture should be evaluated as a stack of interacting trade-offs. A shared, coherent cache can simplify some communication patterns, while a multi-die design can increase memory capacity and enable modularity. The practical impact depends on workload behavior, system configuration, software maturity, and the cost of moving data.

## 2. Scope and Method

### 2.1 Scope

The primary comparison is between B200 and MI355X. Product-level specifications are distinguished from architectural properties and from system-level configuration data. Where relevant, values for a specific system (for example, an HGX B200 configuration) are identified as such rather than treated as universal properties of every card or server.

The paper also refers to publicly described next-generation products, including AMD MI455X and NVIDIA Rubin, to illustrate possible design directions. These references are forward-looking context and are not part of the primary B200-versus-MI355X comparison.

### 2.2 Method

This is a qualitative, documentary comparison. The source set consists of vendor architecture and product documentation, programming and memory-model documentation, and published research or microbenchmarking studies. Features are grouped by layer and compared using four questions: what is documented for each product, what benefit the design may provide, what costs or constraints it may introduce, and which claims require workload-level measurement.

No new hardware measurements were performed for this paper. Peak throughput and bandwidth values are theoretical or vendor-published figures unless a cited source explicitly identifies them as measured. Performance implications are therefore framed as hypotheses or workload-dependent consequences, not as benchmark results.

## 3. Architectural Context: Scaling Beyond a Monolithic Die

Large accelerator dies face constraints from reticle size, manufacturing yield, and the cost of placing all functions on a leading-edge process. Multi-die packages can address these constraints by dividing compute and I/O functions among dies. Smaller compute dies can improve the number of usable die candidates per wafer under simplified defect models, while separate I/O dies can place less scaling-sensitive functions on a different process node.

A simplified Poisson model estimates the probability of a defect-free die as \(Y=e^{-DA}\), where \(D\) is defect density and \(A\) is die area. This model is illustrative: it omits defect clustering, redundancy, die harvesting, wafer-edge losses, packaging yield, and the fact that a product may use partially functional dies. It should not be interpreted as a manufacturing-yield estimate for either product.

The two products take different packaging approaches. B200 combines two large compute dies connected by NVIDIA's high-bandwidth die-to-die interface. MI355X combines multiple compute dies (XCDs) with I/O dies in a chiplet package. The distinction does not by itself establish which product is faster. It determines where locality exists, which resources are shared, and how the implementation and software must handle communication.

## 4. Comparison Across the Accelerator Stack

### 4.1 Package and Die Organization

Vendor documentation describes B200 as a two-die design whose dies communicate through NV-HBI. MI355X uses eight compute dies and two I/O dies. The MI355X arrangement separates compute from I/O functions and can use different process technologies for those components; the package and inter-die links add their own design and manufacturing costs [1–3, 7–8].

The architectural trade-off is not simply “large die versus small dies.” A multi-die design may improve modularity and yield economics, but it introduces communication paths whose bandwidth, latency, and topology affect workloads. A design that hides die boundaries in hardware can simplify software assumptions; a design that exposes more locality information may offer useful partitioning and placement options.

### 4.2 Work Distribution and Compute Units

AMD's compute units (CUs) and NVIDIA's streaming multiprocessors (SMs) differ in execution width, scheduling, register organization, and local-memory resources. The MI355X documentation describes CDNA 4 CUs with wave-based execution and local data share (LDS). Blackwell documentation describes SM partitions, warps, shared memory, and additional mechanisms for moving tiles and managing matrix accumulators [1, 3, 6, 8].

These units cannot be compared by counting CUs and SMs alone: they are not equivalent units of work. Effective throughput depends on instruction mix, occupancy, data movement, matrix-unit utilization, compiler scheduling, and how well a kernel maps to each architecture. Likewise, hardware scheduling should be described at the documented scope; a GPU-level scheduler does not imply that every block can be placed without locality or resource constraints.

### 4.3 Matrix Engines and Numerical Formats

Both platforms provide specialized matrix-multiplication hardware. AMD exposes matrix fused multiply-add operations (MFMA) through its instruction and programming stack. NVIDIA Blackwell provides Tensor Cores and asynchronous matrix operations, including mechanisms that can accumulate results in tensor memory while other work proceeds [1, 3, 6, 8].

Asynchronous data movement and accumulation can allow computation to overlap with loading or storing tiles, but the benefit depends on pipeline depth, tile sizes, synchronization, and occupancy. AMD's published peak rates and support for the OCP microscaling formats are relevant counterpoints; NVIDIA also documents its own low-precision formats and scaling schemes. Format names alone do not establish numerical equivalence. Accuracy, scaling granularity, conversion cost, and model-level quality must be evaluated for the intended workload.

| Dimension | NVIDIA B200 | AMD Instinct MI355X | Interpretation |
|---|---|---|---|
| Matrix engine | Blackwell Tensor Cores; asynchronous operations are documented | CDNA 4 matrix instructions, including MFMA | Compare per-kernel utilization and precision, not only peak rates |
| Data movement | Tensor Memory Accelerator (TMA) supports tiled transfers | AMD provides architecture-specific memory and matrix mechanisms | Overlap depends on kernel structure and compiler support |
| Low-precision support | Includes NVIDIA formats and OCP microscaling support, subject to product/software details | Supports OCP microscaling formats, subject to product/software details | Validate format support and accuracy against current documentation |

### 4.4 Cache, Memory, and Locality

The source material describes B200 as exposing a large L2 shared across its SMs and MI355X as having a private L2 associated with each XCD, backed by an I/O-die Infinity Cache and HBM. The cited documentation should be consulted for exact cache sizes, policies, and visibility guarantees [1–3, 7–8].

A shared cache can provide a common reuse point for data accessed by multiple compute units, though its partitions may not have uniform access latency. A distributed cache hierarchy can provide local reuse close to each compute die, but data reuse across dies may require additional movement or may not be satisfied by a local cache. In either case, effective performance depends on access pattern, placement, cache policy, and contention.

The supplied comparison reports MI355X memory capacity of 288 GB and bandwidth of 8 TB/s, and reports a B200 system configuration with 180 GB usable memory at 8 TB/s [2, 7]. These are configuration-sensitive figures: usable capacity may differ from physical capacity, and system-vendor specifications should not be conflated with the GPU architecture itself. Both figures should be rechecked against the precise board and server documentation being compared.

### 4.5 Synchronization and Memory Visibility

Device-scope synchronization is one of the most consequential areas for multi-die kernels. On systems with a shared coherence point, a producer and consumer on different compute units may exchange data through the coherent hierarchy. On systems with multiple locality domains, a handoff may involve additional cache maintenance or data movement, depending on the memory region, scope, and implementation.

The AMDGPU memory-model documentation cited in the source describes cache behavior for particular AMD GPU generations and targets, including gfx942 [5]. That documentation is not, by itself, sufficient evidence for every MI355X behavior. Before making product-specific claims about writebacks, invalidations, kernel-boundary flushing, or acquire/release costs, the relevant CDNA 4 programming documentation and emitted instructions must be verified. Similarly, NVIDIA fence semantics should be described from the relevant CUDA and architecture documentation rather than inferred solely from the presence of a shared L2 [6].

For kernels such as split-K matrix multiplication, persistent work queues, and split-KV attention, synchronization frequency and the amount of data exchanged can influence performance. A valid comparison should measure these kernels with equivalent algorithms, memory ordering, data types, and software versions, and should report both latency and throughput.

### 4.6 Scale-Up Interconnect and System Topology

At the system level, NVIDIA systems commonly use NVLink and NVSwitch for GPU-to-GPU communication. AMD systems use their supported GPU interconnects and platform-specific topologies. The supplied source contrasts a direct-link mesh with an NVSwitch fabric and discusses larger rack-scale systems. Effective bandwidth depends on topology, link directionality, number of active links, routing, and collective communication; aggregate figures should not be compared as if they were single-link bandwidth [2, 7, 9–10].

For multi-GPU training, all-reduce and all-to-all performance can dominate. Single-peer peak bandwidth is therefore not a sufficient measure. Future work should report measured collectives across the actual node and rack configurations, including scaling efficiency and contention.

### 4.7 Host Integration, Software, and Partitioning

Host connectivity ranges from PCI Express to coherent CPU-GPU links, with different bandwidth, latency, and memory-sharing properties. AMD's MI300A provides an example of a package integrating CPU and GPU components with shared HBM; NVIDIA's Grace-family systems provide a different coherent CPU-GPU integration path [2, 7–10]. These platform details matter for workloads that move state between host and accelerator, but they should be separated from standalone accelerator comparisons.

The software ecosystems also differ. CUDA and ROCm/HIP provide programming models, compilers, runtime libraries, and optimized kernels. Portability, library availability, compiler maturity, binary compatibility, and support for new numerical formats can affect time-to-performance. Statements that one platform supports a feature “first” or that code is portable across a generation must be tied to specific library and compiler versions.

GPU partitioning mechanisms expose different resource boundaries. NVIDIA Multi-Instance GPU (MIG) and AMD partitioning modes divide compute and memory resources according to product-specific rules. The number of instances, isolation guarantees, and resource assignments should be checked against current product documentation; partition counts alone do not establish equivalent service quality [4, 6].

## 5. Workload Implications and Testable Hypotheses

The architectural observations above motivate several hypotheses. They are not performance conclusions until tested on the specified hardware and software stack.

1. **Cross-unit data exchange:** Kernels with frequent device-scope handoffs may be sensitive to cache-coherence and memory-visibility costs. Measure handoff latency and compare variants that reduce synchronization frequency.
2. **Local reuse:** Kernels with strong tile reuse may benefit from mapping work to preserve cache locality. On MI355X, test alternative workgroup mappings and verify placement and cache behavior with supported profiling tools rather than assuming a fixed dispatch order.
3. **Capacity-bound workloads:** Workloads whose model state or batch size approaches available memory may benefit from greater usable capacity, even if peak compute throughput is similar. Report usable capacity, reserved memory, batch size, context length, and throughput together.
4. **Communication-bound multi-GPU workloads:** Distributed training and inference can be limited by topology and collective performance. Measure end-to-end collectives rather than extrapolating from individual link specifications.
5. **Software maturity:** Library coverage and compiler behavior can dominate results for recently introduced operators or data formats. Record exact software versions and whether kernels use vendor libraries or custom implementations.

### 5.1 Locality-Aware Workgroup Mapping

For workloads with reusable tiles, a kernel may assign nearby logical tiles to workgroups likely to share a locality domain. The mapping below is pseudocode, not a guarantee of placement on a particular XCD. A real implementation must use documented placement controls where available and measure the resulting cache behavior.

```cpp
// Illustrative logical tile ordering. Hardware placement is implementation-dependent.
int logical_tile = map_hardware_workgroup_to_logical_tile(workgroup_id);
int tile_m = logical_tile / tiles_n;
int tile_n = logical_tile % tiles_n;
```

The purpose is to make the experiment explicit: compare a baseline schedule with locality-aware tile order, then report cache hit rates, memory traffic, occupancy, and end-to-end kernel time. A mapping that improves locality can still hurt load balance or reduce parallelism, so results must be reported across representative problem sizes.

### 5.2 Benchmarking Protocol

A reproducible evaluation should:

- identify exact accelerator SKU, system configuration, firmware, driver, runtime, compiler, and library versions;
- use equivalent algorithms, input shapes, precision modes, and correctness tolerances;
- separate warm-up from timed runs and report repeated measurements with variability;
- report latency, throughput, memory use, power where available, and kernel-level profiler counters;
- distinguish single-GPU, multi-GPU, and rack-scale results; and
- publish source code, build instructions, and raw measurement data where licensing permits.

## 6. Discussion

The comparison suggests two broad design emphases. NVIDIA's Blackwell system aims to provide high internal connectivity and a large shared memory hierarchy, which can simplify some forms of cross-unit reuse. AMD's multi-die design emphasizes modular compute, high memory capacity, and configurable partitioning. Neither emphasis is universally superior: shared resources can become contention points, while distributed resources can require careful locality management.

The distinction between architectural capability and observed performance is essential. A specification sheet can show capacity, bandwidth, and arithmetic peak rates, but application performance depends on where data resides, how often synchronization occurs, whether matrix units remain busy, and what the software stack can execute efficiently. Hardware generation and system configuration also matter: comparing one board's memory capacity with another system's usable capacity, or comparing unidirectional and bidirectional bandwidth, can lead to misleading conclusions.

Public descriptions of MI455X/CDNA 5 and NVIDIA Rubin point toward continued convergence in multi-die packaging, memory capacity, and rack-scale interconnects [9–10]. These roadmaps should be treated as vendor-announced designs until independently measured systems and complete specifications are available.

## 7. Limitations

This draft is based on the supplied comparison and its source list; it does not independently verify every specification or performance claim. Some listed sources lack full bibliographic metadata, publication dates, persistent identifiers, and direct URLs. Several claims depend on particular board configurations, software versions, or memory-model targets. The paper also contains no original benchmark data, cost analysis, energy measurements, or controlled workload results. Consequently, its workload implications are hypotheses and should not be read as a ranking of the products.

Before publication, each numerical claim should be checked against a primary source, each software behavior should be reproduced on the stated target, and all comparisons should state configuration and measurement methodology. Claims concerning cache coherence, instruction emission, kernel-boundary behavior, and future products especially require direct source verification.

## 8. Conclusion

This paper frames the B200-versus-MI355X comparison as a study of locality across the accelerator stack. Package design determines the communication fabric; cache and memory organization determine where data can be reused; execution and matrix engines shape the available compute pipeline; and system links and software determine how those capabilities scale to real workloads.

The practical choice should therefore be based on measured workload behavior rather than peak FLOPS alone. Cache reuse, memory capacity, synchronization frequency, collective communication, and software support should all be evaluated on the intended system. A rigorous follow-up study should pair the documentary comparison here with controlled microbenchmarks and representative model workloads.

## References

The entries below are carried forward from the supplied source document. Complete authorship, publication dates, versions, URLs, and access dates should be added and verified before external submission.

[1] AMD, “AMD Instinct MI350 Series Microarchitecture,” ROCm documentation.

[2] AMD, “AMD Instinct MI355X Specifications,” product documentation.

[3] AMD, “AMD CDNA 4 Architecture,” architecture white paper.

[4] AMD, “AMD Instinct MI300X GPU Partitioning Overview.”

[5] LLVM Project, “User Guide for AMDGPU Backend,” sections on the GFX942 memory model and generic processor targets.

[6] NVIDIA, “Tuning CUDA Applications for Blackwell.”

[7] NVIDIA, “NVIDIA DGX B200 Specifications.”

[8] NVIDIA, “NVIDIA Blackwell Architecture,” architecture and technical documentation.

[9] AMD, “Introducing AMD CDNA 5 Architecture,” architecture white paper.

[10] NVIDIA, “Inside the NVIDIA Rubin Platform” and “Inside NVIDIA Rubin GPU Architecture,” technical publications.

[11] Choudhary et al., “Optimizing Attention on GPUs by Exploiting GPU Architectural NUMA Effects,” Duke University and AMD.

[12] Jarmusch and Chandrasekaran, “Microbenchmarking NVIDIA's Blackwell Architecture.”

[13] “DGNA: Dissecting GPU NUMA Architecture through Microbenchmarking and Data Analysis.”

[14] “AMD's Instinct MI455X: Aiming for the Sun,” Chips and Cheese.

[15] “Kyber Rack: Nvidia Shows Rubin Ultra Boards,” heise.
