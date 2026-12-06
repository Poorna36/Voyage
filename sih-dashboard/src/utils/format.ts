/** Format a measured number, or an em dash when the API reports it as not measured. */
export function fmt(value: number | null | undefined, digits = 2, scale = 1): string {
  return typeof value === 'number' && Number.isFinite(value) ? (value * scale).toFixed(digits) : '—';
}
