/** Pass sizes the diffusion models like (no DOM, so node tests can import it). */
export const LONG_SIDES = [1024, 1328] as const;
export type LongSide = (typeof LONG_SIDES)[number];

/** Width and height for a view of this aspect: the long side given, both multiples of 16. */
export function renderSize(aspect: number, long: LongSide): [number, number] {
  const short = Math.max(16, Math.round((aspect >= 1 ? long / aspect : long * aspect) / 16) * 16);
  return aspect >= 1 ? [long, short] : [short, long];
}
