// 'bound-exceeded': a count beyond what float32 represents exactly
// 'table-overflow' / 'table-underflow': C[n] · S[n] could overflow float32, or C[n] < 2^-100 falls outside the kernel's error bound
// 'device-limits': the device cannot hold the kernel or a buffer, so nothing is truncated or split silently
// Errors from src/chess or src/search raised while validating are attached as the cause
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
