/**
 * Errors raised by the internal GPU selection module (docs/MILESTONE2_GPU_SELECTION_SPEC.md)
 *
 * 'invalid-snapshot' means the tree handed to the serializer breaks a CPU invariant or is not a tree
 * 'move-order' means a move identifier cannot be given a key that preserves canonical MoveId order exactly
 * 'bound-exceeded' means a count exceeds a bound that keeps the float32 representation exact (§3.6)
 * 'table-overflow' means C[n] · S[n] could overflow float32, which WGSL may assume never happens
 * 'table-underflow' means some C[n] would be below 2^-100, outside the error model of §6
 * 'invalid-options' means the PUCT options or the table length are malformed
 *
 * Host dispatch (P3):
 * 'webgpu-unavailable' means no adapter was returned, or only a software (fallback) adapter
 * 'device-limits' means the device's limits cannot hold the kernel or a buffer, so nothing is truncated or split silently
 * 'invalid-request' means a selection call is malformed: non-u32 node indices, tables too short for the snapshot, or resources from another device
 * 'resource-destroyed' means a snapshot, table set, or selector was used after destroy()
 * 'webgpu-error' means a WebGPU error scope reported a validation, out-of-memory, or internal error; its message is included
 * 'device-lost' means the device was lost before or during the call
 * 'readback-failed' means mapping a result buffer for reading failed
 *
 * Stage 0 and Stage 1 errors raised while validating are attached as the cause rather than rethrown unchanged,
 * so every serializer failure has one type that names the GPU-side reason
 */
export type GpuSelectionErrorCode =
  | 'invalid-snapshot'
  | 'move-order'
  | 'bound-exceeded'
  | 'table-overflow'
  | 'table-underflow'
  | 'invalid-options'
  | 'webgpu-unavailable'
  | 'device-limits'
  | 'invalid-request'
  | 'resource-destroyed'
  | 'webgpu-error'
  | 'device-lost'
  | 'readback-failed';

export class GpuSelectionError extends Error {
  readonly code: GpuSelectionErrorCode;

  constructor(code: GpuSelectionErrorCode, message: string, options?: { cause?: unknown }) {
    super(message, options);
    this.name = 'GpuSelectionError';
    this.code = code;
  }
}
