/**
 * Errors raised by the Milestone 3 Phase A GPU-resident descent (docs/MILESTONE3_GPU_DESCENT_SPEC.md §7.3)
 *
 * 'invalid-options' means the search or GPU options are malformed
 * 'bound-exceeded' means a count would leave the exact float32 range of §3.5, or the walk depth limit; raised before any GPU write
 * 'capacity-exceeded' means the arena cannot hold the batch within the node limit or the device's storage binding size
 * 'device-limits' means the device cannot run the descent kernel
 * 'webgpu-error' means a WebGPU error scope reported a validation, out-of-memory or internal error, or a Milestone 2 helper failed
 * 'device-lost' means the device was lost
 * 'readback-failed' means mapping a result buffer failed
 * 'kernel-status' means the kernel reported a failure status (§11), for example VISIT_SUM_MISMATCH
 * 'invalid-walk' means a walk record failed the structural validation of §7.2
 * 'gpu-failed' means the search was poisoned by an earlier GPU failure; only read-only reporting remains available
 * 'disposed' means the search or arena was used after dispose()
 */
export type GpuDescentErrorCode =
  | 'invalid-options'
  | 'bound-exceeded'
  | 'capacity-exceeded'
  | 'device-limits'
  | 'webgpu-error'
  | 'device-lost'
  | 'readback-failed'
  | 'kernel-status'
  | 'invalid-walk'
  | 'gpu-failed'
  | 'disposed';

export class GpuDescentError extends Error {
  readonly code: GpuDescentErrorCode;

  constructor(code: GpuDescentErrorCode, message: string, options?: { cause?: unknown }) {
    super(message, options);
    this.name = 'GpuDescentError';
    this.code = code;
  }
}
